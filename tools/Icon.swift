import AppKit

// Original mark, same three strokes as web/mark.svg. Only used by iconutil.
let path = CommandLine.arguments[1]
for base in [16,32,128,256,512] {
    for scale in [1,2] {
        let n = base * scale
        let bitmap=NSBitmapImageRep(bitmapDataPlanes:nil,pixelsWide:n,pixelsHigh:n,bitsPerSample:8,samplesPerPixel:4,hasAlpha:true,isPlanar:false,colorSpaceName:.deviceRGB,bytesPerRow:0,bitsPerPixel:0)!
        NSGraphicsContext.saveGraphicsState()
        let g = NSGraphicsContext(bitmapImageRep:bitmap)!
        NSGraphicsContext.current = g
        let ctx = g.cgContext
        ctx.scaleBy(x:CGFloat(n)/1024, y:CGFloat(n)/1024)
        let rect=NSRect(x:93,y:93,width:838,height:838)
        let face=NSBezierPath(roundedRect:rect,xRadius:189,yRadius:189)
        NSColor(srgbRed:0.068,green:0.092,blue:0.114,alpha:1).setFill()
        face.fill()
        NSColor(srgbRed:0.29,green:0.36,blue:0.43,alpha:1).setStroke()
        face.lineWidth=5
        face.stroke()
        ctx.translateBy(x:208,y:858)
        ctx.scaleBy(x:16.5,y:-16.5)
        NSColor(srgbRed:0.424,green:0.902,blue:0.824,alpha:1).setFill()
        for seq in [[[1,7],[12,7],[21,19],[16,25]], [[15,7],[36,7],[31,13],[20,13]], [[24,16],[30,16],[18,34],[9,34]]] {
            let stroke=NSBezierPath()
            for (i,p) in seq.enumerated() {
                let point=NSPoint(x:p[0],y:p[1])
                if i==0 { stroke.move(to:point) } else {stroke.line(to:point)}
            }
            stroke.close()
            stroke.fill()
        }
        g.flushGraphics()
        NSGraphicsContext.restoreGraphicsState()
        let suffix=scale==1 ? "" : "@2x"
        let file=path+"/icon_\(base)x\(base)"+suffix+".png"
        try bitmap.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:file))
    }
}
