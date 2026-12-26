import AppKit
import AVFoundation
import WebKit
import UniformTypeIdentifiers

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler {
    private let service = Process()
    private let voice = AVSpeechSynthesizer()
    private let capture = Capture()
    private let output = Pipe()
    private var window: NSWindow!
    private var browser: WKWebView!
    private var home: URL?
    private var quitting = false
    private var launchMessage: NSTextField!
    private var regularFrame: NSRect?
    private var regularBehavior: NSWindow.CollectionBehavior = []
    private lazy var englishVoice = AVSpeechSynthesisVoice(language:"en-US")
    private let stoppedMessage = "Local analysis stopped. Reopen Skycoach to load the models again."
    // The analyzer prints its URL before the models finish loading. Allow time for a first-launch Gatekeeper scan.
    private let startupLimit: TimeInterval = 120
    private var startupTimeout: DispatchWorkItem?
    private var startupTimedOut = false
    private var webContentTerminations: [Date] = []
    #if DIAGNOSTICS
    private let importTestDir: String? = {
        let env=ProcessInfo.processInfo.environment
        return env["SKYCOACH_TEST_IMPORT"]=="1" ? env["SKYCOACH_TEST_DIR"] : nil
    }()
    private var importTestStarted = false
    private var importTestFinished = false
    #endif

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.appearance = NSAppearance(named: .darkAqua)
        let area = NSScreen.main?.visibleFrame ?? NSRect(x:0,y:0,width:1320,height:880)
        let frame = NSRect(x:0,y:0,width:min(1300,area.width-40),height:min(885,area.height-56))
        window = NSWindow(contentRect:frame,styleMask:[.titled,.resizable,.miniaturizable,.closable],backing:.buffered,defer:false)
        window.delegate = self
        window.isReleasedWhenClosed = false
        window.title = "Skycoach"
        window.backgroundColor = NSColor(srgbRed:0.055,green:0.075,blue:0.09,alpha:1)
        window.minSize = NSSize(width:660,height:560)
        window.setFrameAutosaveName("Skycoach-Main")
        if !window.setFrameUsingName("Skycoach-Main") {window.center()}
        let config = WKWebViewConfiguration()
        config.mediaTypesRequiringUserActionForPlayback = []
        config.userContentController.add(self,name:"coach")
        // In memory only. The random port already gives every launch a fresh web origin,
        // so nothing on disk would be reused; preferences live in UserDefaults.
        config.websiteDataStore = .nonPersistent()
        installScripts(config.userContentController)
        browser=WKWebView(frame:NSRect(origin:.zero,size:frame.size),configuration:config)
        browser.underPageBackgroundColor=window.backgroundColor
        browser.navigationDelegate=self
        browser.uiDelegate=self
        window.contentView=browser
        launchMessage=NSTextField(labelWithString:"Loading the local models…")
        launchMessage.textColor=NSColor.secondaryLabelColor
        launchMessage.alignment = .center
        launchMessage.font=NSFont.systemFont(ofSize:16,weight:.medium)
        launchMessage.frame=NSRect(x:0,y:frame.height/2-15,width:frame.width,height:30)
        launchMessage.autoresizingMask=[.width,.minYMargin,.maxYMargin]
        browser.addSubview(launchMessage)
        capture.send = { [weak self] event,value,finished in
            guard let self, self.home != nil else { finished(); return }
            self.browser.callAsyncJavaScript("return window.receiveNative?.(event, value)",
                arguments:["event":event,"value":value],in:nil,in:.page) { _ in finished() }
        }
        makeMenu()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps:true)
        #if DIAGNOSTICS
        if importTestDir != nil {
            // Covers a hang anywhere, including a page script that never returns.
            DispatchQueue.main.asyncAfter(deadline:.now()+180) { [weak self] in
                self?.finishImportTest(["ok":false,"stage":"deadline","error":"The import test did not finish within 180 seconds."])
            }
        }
        #endif
        launch()
    }

    private func installScripts(_ controller: WKUserContentController) {
        controller.removeAllUserScripts()
        var saved = [String:String]()
        for key in ["deck","voice","markers"] {
            saved[key]=UserDefaults.standard.string(forKey:"sky."+key)
        }
        if let data=try? JSONSerialization.data(withJSONObject:saved) {
            let script=WKUserScript(source:"window.skyPreferences = "+String(decoding:data,as:UTF8.self),injectionTime:.atDocumentStart,forMainFrameOnly:true)
            controller.addUserScript(script)
        }
        #if DIAGNOSTICS
        controller.addUserScript(WKUserScript(source:"""
        window.skyErrors = [];
        addEventListener('error', (e) => skyErrors.push(e.message || 'loading ' + e.target.src), true);
        addEventListener('unhandledrejection', (e) => skyErrors.push(String(e.reason)));
        const log = console.error.bind(console);
        console.error=(...a)=>{skyErrors.push(a.map(String).join(' '));log(...a)};
        """,injectionTime:.atDocumentStart,forMainFrameOnly:true))
        if importTestDir != nil {
            // Records the reader's replies so the test can tell live inference from saved analysis.
            controller.addUserScript(WKUserScript(source:"""
            window.skyReads = [];
            window.WebSocket = class extends WebSocket {
              constructor(...a) {
                super(...a);
                this.addEventListener('message', (e) => {
                  const row = JSON.parse(e.data);
                  if (row.type === 'read') skyReads.push({ active: row.active === true, t: row.t, ms: row.ms });
                });
              }
            };
            """,injectionTime:.atDocumentStart,forMainFrameOnly:true))
        }
        #endif
    }

    private func makeMenu() {
        let bar=NSMenu()
        func add(_ menu: NSMenu) {
            let item = NSMenuItem()
            item.submenu = menu
            bar.addItem(item)
        }
        let app=NSMenu();add(app)
        app.addItem(withTitle:"About Skycoach",action:#selector(NSApplication.orderFrontStandardAboutPanel(_:)),keyEquivalent:"")
        app.addItem(.separator())
        app.addItem(withTitle:"Hide Skycoach",action:#selector(NSApplication.hide(_:)),keyEquivalent:"h")
        app.addItem(withTitle:"Quit Skycoach",action:#selector(NSApplication.terminate(_:)),keyEquivalent:"q")
        let file=NSMenu(title:"File");add(file)
        file.addItem(withTitle:"Open Recording…",action:#selector(openRecording),keyEquivalent:"o").target=self
        file.addItem(withTitle:"Choose Mirrored Window…",action:#selector(openCapture),keyEquivalent:"i").target=self
        file.addItem(.separator())
        file.addItem(withTitle:"Close",action:#selector(NSWindow.performClose(_:)),keyEquivalent:"w")
        let edit=NSMenu(title:"Edit");add(edit)
        for (title,selector,key) in [("Undo","undo:","z"),("Cut","cut:","x"),("Copy","copy:","c"),("Paste","paste:","v"),("Select All","selectAll:","a")] {
            edit.addItem(withTitle:title,action:Selector(selector),keyEquivalent:key)
        }
        let win=NSMenu(title:"Window");add(win)
        win.addItem(withTitle:"Minimize",action:#selector(NSWindow.performMiniaturize(_:)),keyEquivalent:"m")
        win.addItem(withTitle:"Zoom",action:#selector(NSWindow.performZoom(_:)),keyEquivalent:"")
        NSApp.windowsMenu=win;NSApp.mainMenu=bar
    }
    @objc func openRecording() {browser.evaluateJavaScript("document.querySelector('#importButton')?.click()")}
    @objc func openCapture() {browser.evaluateJavaScript("document.querySelector('#mirrorButton')?.click()")}

    private func floatingCoach(_ enabled: Bool) {
        if enabled,regularFrame==nil {
            if window.styleMask.contains(.fullScreen) {
                browser.evaluateJavaScript("window.receiveNative('unfloat','Leave full screen to float the coach.')")
                return
            }
            regularFrame=window.frame
            window.setFrameAutosaveName("")
            window.minSize=NSSize(width:380,height:402)
            window.level = .floating
            // A floating panel must not enter full screen, but may sit over a full-screen window.
            regularBehavior=window.collectionBehavior
            window.collectionBehavior=[.fullScreenAuxiliary]
            let area=window.screen?.visibleFrame ?? window.frame
            let panel=NSRect(x:area.maxX-458,y:area.maxY-496,width:440,height:478)
            window.setFrame(window.constrainFrameRect(panel,to:window.screen),display:true,animate:false)
        } else if !enabled,let frame=regularFrame {
            regularFrame=nil
            window.level = .normal
            window.collectionBehavior=regularBehavior
            window.minSize=NSSize(width:660,height:560)
            window.setFrame(window.constrainFrameRect(frame,to:window.screen),display:true,animate:false)
            window.setFrameAutosaveName("Skycoach-Main")
        }
    }

    private func launch() {
        guard let dir=Bundle.main.resourceURL else { fail("The app resources are missing.");return }
        service.executableURL=dir.appendingPathComponent("analyzer/analyzer")
        service.currentDirectoryURL=dir
        service.arguments=["--parent",String(ProcessInfo.processInfo.processIdentifier)]
        service.standardOutput=output
        service.terminationHandler = { [weak self] proc in
            DispatchQueue.main.async {
                guard let self,!self.quitting,!self.startupTimedOut else { return }
                self.startupTimeout?.cancel()
                self.fail(self.stoppedMessage)
            }
        }
        var buffer=Data()
        output.fileHandleForReading.readabilityHandler = { [weak self] f in
            let d=f.availableData
            if d.isEmpty {f.readabilityHandler=nil;return}
            DispatchQueue.main.async {
                guard let self, self.home==nil, !self.startupTimedOut else {return}
                buffer.append(d)
                // Skip the unterminated tail so a split read cannot yield a truncated port.
                let lines=String(decoding:buffer,as:UTF8.self).split(separator:"\n",omittingEmptySubsequences:false).dropLast()
                guard let line=lines.first(where:{$0.hasPrefix("SKYCOACH ")}),
                      let url=URL(string:String(line.dropFirst(9))),
                      url.host=="127.0.0.1",url.scheme=="http",url.port != nil else {return}
                self.home=url
                self.startupTimeout?.cancel()
                self.browser.load(URLRequest(url:url))
            }
        }
        do {try service.run()} catch {fail("Could not start local analysis. "+error.localizedDescription);return}
        let timeout=DispatchWorkItem { [weak self] in
            guard let self,!self.quitting,self.home==nil else {return}
            self.startupTimedOut=true
            self.output.fileHandleForReading.readabilityHandler=nil
            self.stopStalledService()
            self.fail("Local analysis did not finish starting. Quit and reopen Skycoach to try again.")
        }
        startupTimeout=timeout
        DispatchQueue.main.asyncAfter(deadline:.now()+startupLimit,execute:timeout)
    }

    private func stopStalledService() {
        guard service.isRunning else {return}
        service.terminate()
        // A hung process may never act on SIGTERM.
        DispatchQueue.main.asyncAfter(deadline:.now()+3) { [service] in
            if service.isRunning {kill(service.processIdentifier,SIGKILL)}
        }
    }

    private func fail(_ message:String) {
        capture.stop()
        voice.stopSpeaking(at:.immediate)
        floatingCoach(false)
        // Let the page leave mirror mode so it does not keep showing an old call.
        capture.send?("failure",message,{})
        launchMessage?.isHidden=false
        launchMessage?.stringValue=message
        if let view=launchMessage,view.superview==nil,let host=browser {
            view.frame=NSRect(x:0,y:host.bounds.midY-15,width:host.bounds.width,height:30)
            host.addSubview(view)
        }
        #if DIAGNOSTICS
        finishImportTest(["ok":false,"stage":"app","error":message])
        #endif
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        launchMessage.removeFromSuperview()
        #if DIAGNOSTICS
        if importTestDir != nil { importTest() }
        else if let dir=ProcessInfo.processInfo.environment["SKYCOACH_TEST_DIR"] { diagnostic(dir) }
        #endif
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation nav: WKNavigation!, withError error: Error) {
        if (error as NSError).domain==NSURLErrorDomain,(error as NSError).code==NSURLErrorCancelled {return}
        fail("Could not open the local coach. "+error.localizedDescription)
    }
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        #if DIAGNOSTICS
        finishImportTest(["ok":false,"stage":"webcontent","error":"The web content process terminated."])
        #endif
        let now=Date()
        webContentTerminations.removeAll{$0 < now.addingTimeInterval(-60)}
        webContentTerminations.append(now)
        guard webContentTerminations.count < 3 else {
            fail("The coach page crashed repeatedly. Quit and reopen Skycoach to try again.")
            return
        }
        capture.stop()
        voice.stopSpeaking(at:.immediate)
        floatingCoach(false)
        installScripts(webView.configuration.userContentController)
        webView.reload()
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url=action.request.url else { decisionHandler(.cancel);return }
        if url.scheme==home?.scheme && url.host==home?.host && url.port==home?.port {decisionHandler(.allow);return}
        if action.navigationType == .linkActivated && url.scheme=="https" { NSWorkspace.shared.open(url) }
        decisionHandler(.cancel)
    }
    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel=NSOpenPanel()
        panel.canChooseDirectories=false
        panel.allowsMultipleSelection=false
        panel.allowedContentTypes=[.movie,.mpeg4Movie,.quickTimeMovie,.video,.image]
        panel.beginSheetModal(for:window) { r in completionHandler(r == .OK ? panel.urls : nil) }
    }
    func userContentController(_ userContentController:WKUserContentController,didReceive message:WKScriptMessage) {
        guard message.frameInfo.isMainFrame,
              let url=message.frameInfo.request.url, url.host==home?.host,url.port==home?.port,
              let body=message.body as? [String:Any],let command=body["command"] as? String else {return}
        switch command {
        case "prefs":
            guard let prefs=body["value"] as? [String:String], let key=prefs["key"],
                let value=prefs["data"], value.utf8.count<4096,
                ["deck","voice","markers"].contains(key) else {return}
            UserDefaults.standard.set(value,forKey:"sky."+key)
        case "pick":
            if service.isRunning {capture.choose()}
            else {capture.send?("failure",stoppedMessage,{})}
        case "float":floatingCoach(body["value"] as? Bool ?? false)
        case "stop":capture.stop();floatingCoach(false)
        case "pause":capture.pause(body["value"] as? Bool ?? true)
        case "quiet":voice.stopSpeaking(at:.immediate)
        case "speak":
            #if DIAGNOSTICS
            if importTestDir != nil {return} // The import test stays silent even with voice saved as on.
            #endif
            guard let text=body["value"] as? String,text.count<160 else{return}
            voice.stopSpeaking(at:.immediate)
            let utterance=AVSpeechUtterance(string:text)
            utterance.voice=englishVoice
            utterance.rate=0.55
            voice.speak(utterance)
        case "export":
            guard let text=body["value"] as? String else{return}
            guard text.utf8.count<2_000_000 else {
                let alert=NSAlert()
                alert.messageText="Timeline too large to export"
                alert.informativeText="Skycoach can export CSV files under 2 MB. Nothing was saved. Scan a shorter recording to export its timeline."
                alert.beginSheetModal(for:window)
                return
            }
            let panel=NSSavePanel()
            panel.nameFieldStringValue="Skycoach review.csv"
            panel.allowedContentTypes=[.commaSeparatedText]
            panel.beginSheetModal(for:window) { status in
                guard status == .OK,let url=panel.url else{return}
                do {try text.write(to:url,atomically:true,encoding:.utf8)}
                catch {NSAlert(error:error).runModal()}
            }
        default:break
        }
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender:NSApplication)->Bool { true }
    func applicationWillTerminate(_ notification:Notification) {
        quitting=true
        startupTimeout?.cancel()
        capture.stop()
        voice.stopSpeaking(at:.immediate)
        output.fileHandleForReading.readabilityHandler=nil
        if service.isRunning {
            service.terminate()
            let deadline=Date().addingTimeInterval(1)
            while service.isRunning && Date()<deadline {Thread.sleep(forTimeInterval:0.05)}
            if service.isRunning {kill(service.processIdentifier,SIGKILL)}
        }
    }
    #if DIAGNOSTICS
    /// Imports the public practice replay through the page's own file input, then checks live analysis.
    private func importTest() {
        guard !importTestStarted,!importTestFinished else {return}
        importTestStarted=true
        let script="""
        const byId = (id) => document.getElementById(id);
        const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
        let stage = 'ready';
        const until = async (seconds, test) => {
          const end = performance.now() + seconds * 1000;
          while (!test()) {
            if (performance.now() > end) throw new Error('Timed out');
            await sleep(100);
          }
        };
        const state = () => {
          const movie = byId('movie');
          return {
            file: byId('fileName').textContent, engine: byId('engine').textContent,
            title: byId('title').textContent, why: byId('why').textContent,
            clock: byId('clock').textContent, notice: byId('notice').textContent.trim(),
            time: movie.currentTime, paused: movie.paused, readyState: movie.readyState,
            mediaError: movie.error?.message ?? null, hidden: document.hidden,
            reads: window.skyReads.length, errors: window.skyErrors,
          };
        };
        try {
          const input = byId('file'), movie = byId('movie'), play = byId('play');
          await until(60, () => input.onchange && byId('engine').textContent !== 'Starting models');
          stage = 'fixture';
          const response = await fetch('/api/practice.mp4');
          if (!response.ok) throw new Error('Practice fixture returned ' + response.status);
          const file = new File([await response.blob()], 'diagnostic-import.mp4', { type: 'video/mp4' });
          stage = 'import';
          const transfer = new DataTransfer();
          transfer.items.add(file);
          input.files = transfer.files;
          input.dispatchEvent(new Event('change', { bubbles: true }));
          await until(30, () => byId('fileName').textContent === file.name &&
            movie.src.startsWith('blob:') && movie.readyState >= 2 && !play.disabled);
          stage = 'inference';
          const start = movie.currentTime, mark = window.skyReads.length;
          play.click();
          // Distinct frame times past the start show that frames were read during playback.
          const fresh = () => new Set(window.skyReads.slice(mark)
            .filter((r) => r.active && r.ms > 0 && r.t > start + 0.05).map((r) => r.t)).size;
          let shown = false;
          await until(45, () => {
            shown ||= byId('clock').textContent !== '–:––' && / \\d+ ms$/.test(byId('engine').textContent);
            return shown && fresh() >= 3 && !movie.paused && movie.currentTime > start + 1;
          });
          const played = { from: start, to: movie.currentTime, freshFrames: fresh(), ui: state() };
          stage = 'pause';
          play.click();
          await until(5, () => movie.paused && play.getAttribute('aria-label') === 'Play');
          const stopped = movie.currentTime;
          await sleep(1000);
          if (!movie.paused || Math.abs(movie.currentTime - stopped) > 0.05) throw new Error('Playback continued after pause');
          if (window.skyErrors.length) throw new Error('The page logged errors');
          return JSON.stringify({ ok: true, stage: 'complete', played, pausedAt: stopped, final: state() });
        } catch (e) {
          return JSON.stringify({ ok: false, stage, error: String(e.message || e), final: state() });
        }
        """
        browser.callAsyncJavaScript(script,arguments:[:],in:nil,in:.page) { [weak self] result in
            switch result {
            case .success(let value):
                if let text=value as? String,
                   let report=(try? JSONSerialization.jsonObject(with:Data(text.utf8))) as? [String:Any] {
                    self?.finishImportTest(report)
                } else {
                    self?.finishImportTest(["ok":false,"stage":"script","error":"The test returned no report."])
                }
            case .failure(let error):
                self?.finishImportTest(["ok":false,"stage":"script","error":String(describing:error)])
            }
        }
    }

    /// Writes the first outcome only, then quits. Does nothing outside the import test.
    private func finishImportTest(_ report:[String:Any]) {
        guard let dir=importTestDir,!importTestFinished else {return}
        importTestFinished=true
        do {
            let data=try JSONSerialization.data(withJSONObject:report,options:[.prettyPrinted,.sortedKeys])
            try data.write(to:URL(fileURLWithPath:dir).appendingPathComponent("native-import.json"),options:.atomic)
        } catch {
            FileHandle.standardError.write(Data("Could not write native-import.json: \(error)\n".utf8))
        }
        DispatchQueue.main.async { NSApp.terminate(nil) }
    }

    private func diagnostic(_ path:String, attempt:Int=0) {
        DispatchQueue.main.asyncAfter(deadline:.now()+1) {
            let script="""
            JSON.stringify({errors:window.skyErrors,text:document.body.innerText,
              resources:performance.getEntriesByType('resource').map(x=>[x.name,x.responseStatus,x.duration]),
              video:[movie.error?.message,movie.readyState,movie.currentTime,movie.seeking,movie.networkState,movie.paused,movie.buffered.length],
              painted:!paper.hidden && !!document.querySelector('.logline')})
            """
            self.browser.evaluateJavaScript(script) { value,error in
                let text=(value as? String) ?? error?.localizedDescription ?? "No document"
                try? text.write(toFile:path+"/native.json",atomically:true,encoding:.utf8)
                if !text.contains("\"painted\":true") && attempt<28 {
                    self.diagnostic(path,attempt:attempt+1)
                    return
                }
                if ProcessInfo.processInfo.environment["SKYCOACH_SNAPSHOT"] != "1" {
                    DispatchQueue.main.async { NSApp.terminate(nil) }
                    return
                }
                self.browser.takeSnapshot(with:nil){img,_ in
                    if let tiff=img?.tiffRepresentation,let bitmap=NSBitmapImageRep(data:tiff) {
                        try? bitmap.representation(using:.png,properties:[:])?.write(to:URL(fileURLWithPath:path+"/native.png"))
                    }
                    DispatchQueue.main.async { NSApp.terminate(nil) }
                }
            }
        }
    }
    #endif
}
@main struct Skycoach {
    static func main() {
        let app=NSApplication.shared
        let delegate=AppDelegate()
        app.setActivationPolicy(.regular)
        app.delegate=delegate
        withExtendedLifetime(delegate) { app.run() }
    }
}
