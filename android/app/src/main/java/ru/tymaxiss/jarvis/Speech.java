package ru.tymaxiss.jarvis;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.speech.tts.Voice;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/** Only an installed, offline Russian Android voice may receive the reply. */
final class Speech {
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final Runnable changed;
    private final Map<String, Runnable> playing = new LinkedHashMap<>();
    private final TextToSpeech engine;
    private int serial;
    private boolean ready;
    private boolean closed;

    Speech(Context context, Runnable changed) {
        this.changed = changed;
        engine = new TextToSpeech(context.getApplicationContext(), status -> ui.post(() -> {
            if (!closed && status == TextToSpeech.SUCCESS) setup();
            changed.run();
        }));
    }

    private void setup() {
        try {
            Set<Voice> voices = engine.getVoices();
            if (voices == null) return;
            Voice best = null;
            for (Voice v : voices) {
                if (v.isNetworkConnectionRequired() || !"ru".equals(v.getLocale().getLanguage())) continue;
                if (v.getFeatures() != null && v.getFeatures().contains(TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED)) continue;
                if (best == null || v.getQuality() > best.getQuality()) best = v;
            }
            if (best == null || engine.setVoice(best) != TextToSpeech.SUCCESS) return;
            engine.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                public void onStart(String id) {}
                public void onDone(String id) { finished(id); }
                public void onError(String id) { finished(id); }
                public void onStop(String id, boolean interrupted) { finished(id); }
            });
            ready = true;
        } catch (RuntimeException ignored) {
            // Text remains available without a functioning speech engine.
        }
    }

    boolean available() { return ready; }
    boolean speaking() { return !playing.isEmpty(); }

    void say(String text, Runnable done) {
        if (!ready || text.isEmpty()) {
            done.run();
            return;
        }
        String id = "reply-" + (++serial);
        playing.put(id, done);
        try {
            if (engine.speak(text, TextToSpeech.QUEUE_ADD, null, id) == TextToSpeech.SUCCESS) {
                ui.postDelayed(() -> finish(id), 120000);
                return;
            }
        } catch (RuntimeException ignored) {}
        finish(id);
    }

    private void finished(String id) {
        ui.post(() -> finish(id));
    }

    private void finish(String id) {
        Runnable done = playing.remove(id);
        if (done == null) return;
        done.run();
        changed.run();
    }

    void stop() {
        if (!speaking()) return;
        for (Runnable done : playing.values()) done.run();
        playing.clear();
        engine.stop();
    }

    void close() {
        closed = true;
        ui.removeCallbacksAndMessages(null);
        stop();
        engine.shutdown();
    }
}
