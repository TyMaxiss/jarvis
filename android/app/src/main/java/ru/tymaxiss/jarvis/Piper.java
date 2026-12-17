package ru.tymaxiss.jarvis;

import android.content.Context;
import android.content.res.AssetManager;

import com.k2fsa.sherpa.onnx.GeneratedAudio;
import com.k2fsa.sherpa.onnx.OfflineTts;
import com.k2fsa.sherpa.onnx.OfflineTtsConfig;
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

/** On-device ru_RU-dmitri-medium at the desktop's default rate. Worker thread only. */
final class Piper implements AutoCloseable {
    private final OfflineTts tts;

    Piper(Context context) throws IOException {
        AssetManager assets = context.getAssets();
        OfflineTtsConfig config = new OfflineTtsConfig();
        OfflineTtsVitsModelConfig voice = config.getModel().getVits();
        voice.setModel("piper/ru_RU-dmitri-medium.onnx");
        voice.setTokens("piper/tokens.txt");
        voice.setDataDir(dictionary(context).toString());
        config.getModel().setNumThreads(Math.min(2, Runtime.getRuntime().availableProcessors()));
        config.setSilenceScale(1f);
        tts = new OfflineTts(assets, config);
    }

    // Only eSpeak needs real files. Publish a complete private dictionary atomically.
    // The version is the model archive's SHA-256 prefix in voice.gradle.
    private static Path dictionary(Context context) throws IOException {
        Path parent = context.getNoBackupFilesDir().toPath();
        Path ready = parent.resolve("piper-c86d0803");
        if (!Files.isDirectory(ready)) {
            Path staging = parent.resolve("piper-installing");
            copy(context.getAssets(), "piper/espeak-ng-data", staging.resolve("espeak-ng-data"));
            Files.move(staging, ready, StandardCopyOption.ATOMIC_MOVE);
        }
        return ready.resolve("espeak-ng-data");
    }

    private static void copy(AssetManager assets, String name, Path target) throws IOException {
        String[] children = assets.list(name);
        if (children == null) throw new IOException("Missing Piper data");
        if (children.length == 0) {
            try (InputStream input = assets.open(name)) {
                Files.copy(input, target, StandardCopyOption.REPLACE_EXISTING);
            }
        } else {
            Files.createDirectories(target);
            for (String part : children) copy(assets, name + "/" + part, target.resolve(part));
        }
    }

    GeneratedAudio generate(String sentence) {
        return generate(sentence, 1f);
    }

    GeneratedAudio generate(String sentence, float speed) {
        return tts.generate(sentence, 0, speed);
    }

    @Override public void close() {
        tts.release();
    }
}
