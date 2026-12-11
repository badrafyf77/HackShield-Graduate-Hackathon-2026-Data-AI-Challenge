// Emit local face and text regions for dataset redaction. Recognized text is never serialized.
import Foundation
import Vision

struct Scan: Codable {
    let path: String
    let boxes: [[Double]]
    let ok: Bool
}

let encoder = JSONEncoder()
let highRecall = CommandLine.arguments.contains("--high-recall")
while let path = readLine() {
    do {
        let faces = VNDetectFaceRectanglesRequest()
        let text = VNRecognizeTextRequest()
        text.recognitionLevel = highRecall ? .accurate : .fast
        text.usesLanguageCorrection = false
        text.minimumTextHeight = highRecall ? 0.006 : 0.015
        let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path), options: [:])
        try handler.perform([faces, text])
        let rects = (faces.results ?? []).map(\.boundingBox) + (text.results ?? []).map(\.boundingBox)
        let boxes = rects.map { [Double($0.minX), Double(1 - $0.maxY), Double($0.maxX), Double(1 - $0.minY)] }
        let data = try encoder.encode(Scan(path: path, boxes: boxes, ok: true))
        print(String(decoding: data, as: UTF8.self))
    } catch {
        if let data = try? encoder.encode(Scan(path: path, boxes: [], ok: false)) {
            print(String(decoding: data, as: UTF8.self))
        }
    }
}
