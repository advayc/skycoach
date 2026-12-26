// Small ABI for the image model. Keep the Swift/PyTorch training stack out of the app.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <stdio.h>

static void describe_error(NSError *err, char *message) {
    if (message) snprintf(message, 512, "%s", err.localizedDescription.UTF8String ?: "Core ML model error");
}

void *sky_load(const char *source, const char *dest, char *message) {
    @autoreleasepool {
        NSError *error = nil;
        NSURL *package = [NSURL fileURLWithPath:@(source)];
        NSURL *cached = [NSURL fileURLWithPath:@(dest)];
        MLModelConfiguration *cfg = [MLModelConfiguration new];
        cfg.computeUnits = MLComputeUnitsAll;
        MLModel *net = [MLModel modelWithContentsOfURL:cached configuration:cfg error:&error];
        if (!net) {
            NSURL *fresh = [MLModel compileModelAtURL:package error:&error];
            if (!fresh) { describe_error(error, message); return NULL; }
            if (![[NSFileManager defaultManager] moveItemAtURL:fresh toURL:cached error:&error]) cached = fresh;
            net = [MLModel modelWithContentsOfURL:cached configuration:cfg error:&error];
        }
        if (!net) { describe_error(error, message); return NULL; }
        return (__bridge_retained void *)net;
    }
}

int sky_predict(void *model, float *image, int height, int width, float *out, int n, char *message) {
    @autoreleasepool {
        MLModel *net = (__bridge MLModel *)model;
        NSError *error = nil;
        int pixels = height*width;
        MLMultiArray *x = [[MLMultiArray alloc] initWithDataPointer:image
            shape:@[@1, @3, @(height), @(width)] dataType:MLMultiArrayDataTypeFloat32
            strides:@[@(3*pixels), @(pixels), @(width), @1] deallocator:nil error:&error];
        if (!x) { describe_error(error,message); return -1; }
        MLDictionaryFeatureProvider *input = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"rgb": x} error:&error];
        if (!input) { describe_error(error,message); return -1; }
        id<MLFeatureProvider> pred = [net predictionFromFeatures:input error:&error];
        MLMultiArray *output = [pred featureValueForName:@"dets"].multiArrayValue;
        if (!output || output.dataType != MLMultiArrayDataTypeFloat32 ||
            output.count != 6*n || output.shape.count != 3 || output.shape[1].intValue != 6) {
            describe_error(error, message); return -1;
        }
        int row = output.strides[1].intValue, stride = output.strides[2].intValue;
        [output getBytesWithHandler:^(const void *bytes, NSInteger size) {
            const float *raw = (const float *)bytes;
            for (int j = 0; j < 6; ++j) {
                if (stride == 1) memcpy(out+j*n, raw+j*row, n*sizeof(float));
                else for (int i = 0; i < n; ++i) out[j*n+i] = raw[j*row+i*stride];
            }
        }];
        return 0;
    }
}
void sky_free(void *model) { CFRelease(model); }

// Padded batches bound compilation/memory cost while keeping all image math
// on the same accelerator. Validate both dimensions before writing the buffer.
int sky_scores(void *model, float *input, int n, int h, int w, float *output, int labels, char *message) {
    @autoreleasepool {
        MLModel *net = (__bridge MLModel *)model;
        NSError *error = nil;
        int pixels = h * w;
        MLMultiArray *x = [[MLMultiArray alloc] initWithDataPointer:input
            shape:@[@(n), @3, @(h), @(w)] dataType:MLMultiArrayDataTypeFloat32
            strides:@[@(3*pixels),@(pixels),@(w),@1] deallocator:nil error:&error];
        if (!x) { describe_error(error,message); return -1; }
        MLDictionaryFeatureProvider *f = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"bgr": x} error:&error];
        if (!f) { describe_error(error,message); return -1; }
        id<MLFeatureProvider> pred = [net predictionFromFeatures:f error:&error];
        MLMultiArray *scores = [pred featureValueForName:@"scores"].multiArrayValue;
        if (!scores || scores.dataType != MLMultiArrayDataTypeFloat32 || scores.shape.count != 2 ||
            scores.shape[0].intValue != n || scores.shape[1].intValue != labels) {
            describe_error(error,message); return -1;
        }
        int row = scores.strides[0].intValue, stride = scores.strides[1].intValue;
        [scores getBytesWithHandler:^(const void *bytes, NSInteger size) {
            const float *src = (const float *)bytes;
            for (int j=0; j<n; ++j) {
                if (stride==1) memcpy(output+j*labels, src+j*row, labels*sizeof(float));
                else for (int i=0; i<labels; ++i) output[j*labels+i] = src[j*row+i*stride];
            }
        }];
        return 0;
    }
}
