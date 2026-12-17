package ru.tymaxiss.jarvis;

import static org.junit.Assert.*;

import android.app.Instrumentation;
import android.content.Context;
import android.os.SystemClock;

import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import com.k2fsa.sherpa.onnx.GeneratedAudio;

import org.json.JSONObject;
import org.junit.Test;
import org.junit.runner.RunWith;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

@RunWith(AndroidJUnit4.class)
public class VoiceTest {
    @Test public void bundledDmitriProducesSpeech() throws Exception {
        Context app = InstrumentationRegistry.getInstrumentation().getTargetContext();
        try (Piper piper = new Piper(app)) {
            GeneratedAudio audio = piper.generate("Готово.");
            assertEquals(22050, audio.getSampleRate());
            assertTrue(audio.getSamples().length > 2205);
            double power = 0;
            for (float sample : audio.getSamples()) {
                assertTrue(Float.isFinite(sample));
                power += sample * sample;
            }
            assertTrue("Piper returned silence", power / audio.getSamples().length > 1e-6);
            try (Playback playback = new Playback()) {
                long start = SystemClock.elapsedRealtime();
                playback.play(audio);
                playback.awaitEnd();
                assertTrue(SystemClock.elapsedRealtime() - start >= 800L * audio.getSamples().length / 22050);
            }
        }
    }

    @Test public void cancelCutsOffActiveAndLateAudio() {
        GeneratedAudio longClip = new GeneratedAudio(new float[22050 * 10], 22050);
        try (Playback playback = new Playback()) {
            playback.play(longClip);
            long start = SystemClock.elapsedRealtime();
            playback.cancel();
            playback.play(longClip);
            playback.awaitEnd();
            assertTrue(playback.cancelled());
            assertTrue("Waited for cancelled audio", SystemClock.elapsedRealtime() - start < 3000);
        }
    }

    @Test public void muteInterruptsPendingRemoteVoiceWithoutWaitingForServer() throws Exception {
        Instrumentation test = InstrumentationRegistry.getInstrumentation();
        Speech speech = new Speech(test.getTargetContext(), () -> {});
        CountDownLatch requested = new CountDownLatch(1);
        CountDownLatch next = new CountDownLatch(1);
        AtomicInteger acks = new AtomicInteger();
        RemoteVoice remote = new RemoteVoice(71, part -> requested.countDown());
        try {
            test.runOnMainSync(() -> speech.say("Ответ", 1f, 1f, remote, acks::incrementAndGet));
            assertTrue(requested.await(10, TimeUnit.SECONDS));
            JSONObject late = new JSONObject().put("utterance", 71).put("part", 0).put("fallback", "Поздно");
            test.runOnMainSync(() -> {
                speech.stop();
                speech.audio(late);
                speech.say("...", next::countDown);
            });
            assertTrue(next.await(10, TimeUnit.SECONDS));
            assertEquals(1, acks.get());
        } finally {
            test.runOnMainSync(speech::close);
        }
    }

    @Test public void remoteVoiceRejectsInvalidSizesAndReportsOnlyUnspokenText() throws Exception {
        try (Playback playback = new Playback()) {
            RemoteVoice remote = new RemoteVoice(33, part -> {});
            remote.receive(new JSONObject().put("utterance", 12).put("part", 0).put("fallback", "Не тот ответ"));
            remote.receive(new JSONObject().put("utterance", 33).put("part", 0).put("fallback", "Остаток"));
            assertEquals("Остаток", remote.play(playback, 1f));
            remote.receive(new JSONObject().put("utterance", 33).put("part", 0)
                    .put("hz", 24000).put("frames", Integer.MAX_VALUE));
            assertThrows(java.io.IOException.class, () -> remote.play(playback, 1f));
            remote.receive(new JSONObject().put("utterance", 33).put("part", 0)
                    .put("hz", 24000).put("frames", 15).put("pcm", "AQ==").put("end", true));
            assertThrows(java.io.IOException.class, () -> remote.play(playback, 1f));
        }
    }

    @Test public void stopAcknowledgesQueuedRepliesOnceAndAllowsNextTurn() throws Exception {
        Instrumentation test = InstrumentationRegistry.getInstrumentation();
        Speech speech = new Speech(test.getTargetContext(), () -> {});
        AtomicInteger acks = new AtomicInteger();
        CountDownLatch next = new CountDownLatch(1);
        try {
            test.runOnMainSync(() -> {
                speech.say("Первая фраза.", acks::incrementAndGet);
                speech.say("Вторая фраза.", acks::incrementAndGet);
                assertTrue(speech.speaking());
                speech.stop();
                speech.stop();
                assertFalse(speech.speaking());
                assertEquals(2, acks.get());
                // Wait for earlier worker callbacks, including callbacks racing with stop().
                speech.say("...", next::countDown);
            });
            assertTrue(next.await(180, TimeUnit.SECONDS));
            test.runOnMainSync(() -> {
                assertEquals(2, acks.get());
                assertFalse(speech.speaking());
                assertTrue(speech.available());
            });
        } finally {
            test.runOnMainSync(speech::close);
        }
    }
}
