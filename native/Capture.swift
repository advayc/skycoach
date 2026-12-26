import AppKit
import AVFoundation
import CoreImage
import CoreGraphics
import ScreenCaptureKit
import os

private final class FrameGateRelease {
    private let semaphore: DispatchSemaphore
    private let lock = NSLock()
    private var released = false

    init(_ semaphore: DispatchSemaphore) { self.semaphore = semaphore }

    /// Returns true for the call that actually released the gate.
    @discardableResult func release() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !released else { return false }
        released = true
        semaphore.signal()
        return true
    }
}

/// Native single-window capture. Never lists all windows or uses Accessibility.
final class Capture: NSObject, SCStreamOutput, SCStreamDelegate, SCContentSharingPickerObserver {
    var send: ((String, String, @escaping () -> Void) -> Void)?
    private var stream: SCStream?
    private let queue = DispatchQueue(label: "ca.advay.skycoach.frames", qos: .userInitiated)
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let frameGate = DispatchSemaphore(value: 1)
    private var generation = 0
    // Frames whose page call outlived the fallback in a row. Main queue only.
    private var stalls = 0
    private var expectingSelection = false
    // SCStream delivers frames on a background queue. Paused sessions should
    // avoid the JPEG conversion altogether, including just after a switch.
    private let gate = OSAllocatedUnfairLock(initialState: false)
    private var enabled: Bool {
        get { gate.withLock { $0 } }
        set { gate.withLock { $0 = newValue } }
    }

    func choose() {
        stop()
        expectingSelection = true
        let picker = SCContentSharingPicker.shared
        var config = SCContentSharingPickerConfiguration()
        config.allowedPickerModes = [.singleWindow]
        config.allowsChangingSelectedContent = false
        config.excludedBundleIDs = [Bundle.main.bundleIdentifier ?? "ca.advay.skycoach"]
        picker.defaultConfiguration = config
        picker.add(self)
        picker.isActive = true
        picker.present(using: .window)
    }

    func stop() {
        generation += 1
        expectingSelection = false
        enabled = false
        let picker = SCContentSharingPicker.shared
        picker.remove(self)
        picker.isActive = false
        guard let old = stream else { return }
        stream = nil
        old.stopCapture(completionHandler: { _ in })
    }

    func pause(_ paused: Bool) { enabled = !paused }

    private func notify(_ event: String, _ value: String = "") {
        send?(event, value, {})
    }

    func contentSharingPicker(_ picker: SCContentSharingPicker, didCancelFor stream: SCStream?) {
        DispatchQueue.main.async {
            guard self.expectingSelection else { return }
            self.stop()
            self.notify("cancel")
        }
    }

    func contentSharingPickerStartDidFailWithError(_ error: Error) {
        DispatchQueue.main.async {
            self.stop()
            self.notify("failure", error.localizedDescription)
        }
    }

    func contentSharingPicker(_ picker: SCContentSharingPicker, didUpdateWith filter: SCContentFilter, for stream: SCStream?) {
        DispatchQueue.main.async {
            guard self.expectingSelection else { return }
            self.expectingSelection = false
            self.start(filter)
        }
    }

    private func start(_ filter: SCContentFilter) {
        let size = filter.contentRect.size
        guard size.width >= 100, size.height >= 180 else {
            stop()
            notify("failure", "Choose a larger window with the full phone visible.")
            return
        }
        let config = SCStreamConfiguration()
        let factor = min(1560.0 / size.height, 1920.0 / size.width, CGFloat(filter.pointPixelScale))
        config.width = max(2, Int(size.width * factor) / 2 * 2)
        config.height = max(2, Int(size.height * factor) / 2 * 2)
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.colorSpaceName = CGColorSpace.sRGB
        config.minimumFrameInterval = CMTime(value: 1, timescale: 12)
        config.queueDepth = 3
        config.showsCursor = false
        config.capturesAudio = false
        config.ignoreShadowsSingleWindow = true
        config.scalesToFit = true
        stalls = 0
        let next = SCStream(filter: filter, configuration: config, delegate: self)
        stream = next
        do {
            try next.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        } catch {
            stop()
            notify("failure",error.localizedDescription)
            return
        }
        let token = generation
        next.startCapture { [weak self] error in
            DispatchQueue.main.async {
                guard let self, self.generation == token else { return }
                if let error {
                    self.stop()
                    self.notify("failure",error.localizedDescription)
                } else {
                    self.notify("connected")
                    self.enabled = true
                }
            }
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        DispatchQueue.main.async {
            guard stream === self.stream else { return }
            self.stop()
            self.notify("failure",error.localizedDescription)
        }
    }

    func streamDidBecomeInactive(_ stream: SCStream) {
        DispatchQueue.main.async {
            guard stream === self.stream else { return }
            self.stop()
            self.notify("ended")
        }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard enabled, type == .screen, sampleBuffer.isValid,
              let meta = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer,createIfNecessary:false) as? [[SCStreamFrameInfo: Any]],
              let raw = meta.first?[.status] as? Int, SCFrameStatus(rawValue:raw) == .complete,
              let pixels = sampleBuffer.imageBuffer, frameGate.wait(timeout:.now()) == .success else { return }
        let started = DispatchTime.now().uptimeNanoseconds
        let image = CIImage(cvPixelBuffer:pixels)
        guard let data = context.jpegRepresentation(of: image, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
            options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.92]) else {
            frameGate.signal()
            return
        }
        let value = data.base64EncodedString()
        DispatchQueue.main.async {
            // A page that stops answering gets no more frames until a late reply arrives.
            guard self.enabled,stream === self.stream,self.stalls < 2,
                  DispatchTime.now().uptimeNanoseconds - started < 240_000_000,
                  let send = self.send else { self.frameGate.signal();return }
            let release=FrameGateRelease(self.frameGate)
            DispatchQueue.main.asyncAfter(deadline:.now()+1) { if release.release() { self.stalls += 1 } }
            send("frame",value,{ release.release(); self.stalls = 0 })
        }
    }
}
