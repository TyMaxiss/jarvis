package ru.tymaxiss.jarvis;

import static org.junit.Assert.*;

import android.app.Activity;
import android.app.AlertDialog;
import android.app.Instrumentation;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.os.SystemClock;
import android.util.Base64;
import android.view.View;
import android.widget.TextView;

import androidx.test.core.app.ActivityScenario;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import com.google.zxing.BinaryBitmap;
import com.google.zxing.DecodeHintType;
import com.google.zxing.RGBLuminanceSource;
import com.google.zxing.common.HybridBinarizer;
import com.google.zxing.qrcode.QRCodeReader;

import org.json.JSONObject;
import org.junit.Assume;
import org.junit.Test;
import org.junit.runner.RunWith;

import java.io.FileOutputStream;
import java.io.IOException;
import java.lang.reflect.Field;
import java.util.Arrays;
import java.util.Collections;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Predicate;

/** Started by tests/test_phone_android.py with a short-lived QR from the real Python TLS server. */
@RunWith(AndroidJUnit4.class)
public class PhoneTest implements Link.Listener {
    private final LinkedBlockingQueue<JSONObject> messages = new LinkedBlockingQueue<>();
    private String failure;

    public void message(Link link, JSONObject message) {
        messages.add(message);
    }

    public void disconnected(Link link, String reason) {
        failure = reason;
        messages.add(new JSONObject());
    }

    private JSONObject until(String kind) throws Exception {
        for (int i = 0; i < 40; ++i) {
            JSONObject message = messages.poll(20, TimeUnit.SECONDS);
            assertNotNull("Timed out waiting for " + kind, message);
            if (!message.has("type")) fail(failure);
            if (message.getString("type").equals(kind)) return message;
            assertNotEquals("Unexpected permission dialog", "confirm", message.getString("type"));
            assertNotEquals("Unexpected save dialog", "save", message.getString("type"));
        }
        throw new AssertionError(kind);
    }

    private static String decode(String encoded) throws Exception {
        byte[] png = Base64.decode(encoded, Base64.URL_SAFE | Base64.NO_WRAP);
        Bitmap bitmap = BitmapFactory.decodeByteArray(png, 0, png.length);
        int width = bitmap.getWidth(), height = bitmap.getHeight();
        int[] pixels = new int[width * height];
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height);
        RGBLuminanceSource source = new RGBLuminanceSource(width, height, pixels);
        // The fixture is a pixel-aligned PNG, not a frame with camera perspective.
        return new QRCodeReader().decode(new BinaryBitmap(new HybridBinarizer(source)),
                Collections.singletonMap(DecodeHintType.PURE_BARCODE, true)).getText();
    }

    private void waitFor(ActivityScenario<MainActivity> app, Predicate<MainActivity> check, String step) {
        waitFor(app, check, step, 25000);
    }

    private void waitFor(ActivityScenario<MainActivity> app, Predicate<MainActivity> check, String step,
                         long timeoutMs) {
        long end = SystemClock.elapsedRealtime() + timeoutMs;
        AtomicBoolean ok = new AtomicBoolean();
        while (SystemClock.elapsedRealtime() < end) {
            app.onActivity(a -> {
                TextView error = a.findViewById(R.id.error);
                if (error.isShown()) fail(step + " " + error.getText());
                ok.set(check.test(a));
            });
            if (ok.get()) return;
            SystemClock.sleep(120);
        }
        fail(step);
    }

    private static AlertDialog dialog(MainActivity activity) {
        try {
            Field field = MainActivity.class.getDeclaredField("confirmation");
            field.setAccessible(true);
            return (AlertDialog) field.get(activity);
        } catch (ReflectiveOperationException e) {
            throw new AssertionError(e);
        }
    }

    private static void shot(MainActivity activity, View view, String name) {
        Bitmap bitmap = Bitmap.createBitmap(view.getWidth(), view.getHeight(), Bitmap.Config.ARGB_8888);
        view.draw(new Canvas(bitmap));
        try (FileOutputStream stream = activity.openFileOutput(name, Context.MODE_PRIVATE)) {
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, stream);
        } catch (IOException e) {
            throw new AssertionError(e);
        }
    }

    private void say(Link client, int value) {
        short[] frame = new short[Frames.SAMPLES];
        for (int i = 0; i < 50; i++) {
            Arrays.fill(frame, i < 23 ? (short) value : 0);
            client.audio(1, frame);
            SystemClock.sleep(8);
        }
    }

    /** Go through the installed scanner Activity, including its runtime AndroidX dependencies. */
    private static void openScanner(ActivityScenario<MainActivity> app) {
        Instrumentation test = InstrumentationRegistry.getInstrumentation();
        Instrumentation.ActivityMonitor opened = test.addMonitor(Scanner.class.getName(), null, false);
        try {
            app.onActivity(a -> a.findViewById(R.id.scan).performClick());
            Activity camera = test.waitForMonitorWithTimeout(opened, 20000);
            assertNotNull("Camera did not open", camera);
            test.waitForIdleSync();
            test.runOnMainSync(camera::finish);
            test.waitForIdleSync();
        } finally {
            test.removeMonitor(opened);
        }
    }

    @Test public void scannedCodeAuthenticatesAndMicStops() throws Exception {
        String png = InstrumentationRegistry.getArguments().getString("qr");
        Assume.assumeNotNull(png);
        String qr = decode(png);
        Context ctx = InstrumentationRegistry.getInstrumentation().getTargetContext();
        PairStore store = new PairStore(ctx);
        store.forget();
        Endpoint pc = Endpoint.parse(qr);
        String tampered = qr.replace(pc.fingerprint, new String(new char[64]).replace('\0', 'b'));
        Link wrong = new Link(ctx, Endpoint.parse(tampered), true, this);
        wrong.open();
        JSONObject first = messages.poll(20, TimeUnit.SECONDS);
        assertNotNull(first);
        assertFalse(first.has("type"));
        assertTrue(failure, failure.contains("сертификат"));
        assertNull(store.load());

        try (ActivityScenario<MainActivity> app = ActivityScenario.launch(MainActivity.class)) {
            openScanner(app);
            waitFor(app, a -> a.findViewById(R.id.scan).isShown(), "return from scanner");
            app.onActivity(a -> a.pair(qr));
            waitFor(app, a -> a.findViewById(R.id.orb).isShown(), "pair");
            app.onActivity(a -> {
                assertTrue(((TextView) a.findViewById(R.id.screen_mode)).getText().toString()
                        .contains(a.getString(R.string.screen_image)));
                shot(a, a.getWindow().getDecorView(), "screen-auto.png");
                View sound = a.findViewById(R.id.sound);
                if (a.getString(R.string.speech).contentEquals(sound.getContentDescription())) sound.performClick();
                a.findViewById(R.id.orb).performClick();
            });
            waitFor(app, a -> ((TextView) a.findViewById(R.id.reply)).getText().toString().contains("12:00"),
                    "microphone and reply");
            waitFor(app, a -> a.findViewById(R.id.live).isEnabled(), "playback");
            waitFor(app, a -> ((TextView) a.findViewById(R.id.screen_mode)).getText().toString()
                    .contains(a.getString(R.string.screen_request)), "screen setting from PC");
            app.onActivity(a -> {
                assertFalse(a.findViewById(R.id.voice_note).isShown());
                assertTrue(((TextView) a.findViewById(R.id.author)).getText().toString().contains("OpenAI · Marin"));
                shot(a, a.getWindow().getDecorView(), "command.png");
                a.findViewById(R.id.sound).performClick();
                a.findViewById(R.id.orb).performClick();
            });
            waitFor(app, a -> ((TextView) a.findViewById(R.id.reply)).getText().toString().contains("Громкость 40")
                    && a.findViewById(R.id.live).isEnabled(), "muted reply");

            // The PC fixture only records calls. It never powers down or closes a real program.
            app.onActivity(a -> a.findViewById(R.id.orb).performClick());
            waitFor(app, a -> dialog(a) != null && dialog(a).isShowing(), "shutdown prompt");
            app.onActivity(a -> {
                AlertDialog ask = dialog(a);
                TextView text = ask.findViewById(android.R.id.message);
                assertEquals("Выключить компьютер?", text.getText().toString());
                ask.getButton(AlertDialog.BUTTON_NEGATIVE).performClick();
            });
            waitFor(app, a -> a.findViewById(R.id.live).isEnabled() && "Отменено".contentEquals(
                    ((TextView) a.findViewById(R.id.reply)).getText()), "shutdown refused");
            app.onActivity(a -> a.findViewById(R.id.orb).performClick());
            int[] choices = {R.id.save_document, R.id.discard_changes, R.id.leave_on_pc};
            for (int i = 0; i < choices.length; ++i) {
                String filename = "Файл " + (i + 1) + ".txt";
                int choice = choices[i];
                waitFor(app, a -> {
                    AlertDialog ask = dialog(a);
                    if (ask == null || !ask.isShowing() || ask.getWindow().getDecorView().getWidth() == 0) {
                        return false;
                    }
                    TextView text = ask.findViewById(R.id.document);
                    return text != null && text.getText().toString().contains(filename);
                }, "save prompt for " + filename);
                app.onActivity(a -> {
                    AlertDialog ask = dialog(a);
                    if (choice == R.id.save_document) shot(a, ask.getWindow().getDecorView(), "save.png");
                    assertTrue(ask.findViewById(choice).performClick());
                });
            }
            waitFor(app, a -> dialog(a) == null && a.findViewById(R.id.live).isEnabled()
                    && ((TextView) a.findViewById(R.id.reply)).getText().toString().contains("осталось"),
                    "left last document on PC");
            app.onActivity(a -> {
                a.findViewById(R.id.sound).performClick();
                assertTrue(a.findViewById(R.id.once).isSelected());
                assertEquals("Live режим", ((TextView) a.findViewById(R.id.live)).getText().toString());
                a.findViewById(R.id.orb).performClick();
            });
            waitFor(app, a -> a.findViewById(R.id.live).isSelected()
                    && a.getString(R.string.listen).contentEquals(((TextView) a.findViewById(R.id.state)).getText()),
                    "voice command switches from one phrase to Live");
            app.onActivity(a -> a.findViewById(R.id.orb).performClick());
            waitFor(app, a -> a.findViewById(R.id.once).isEnabled(), "stop voice-activated Live");

            // Check both non-acting modes over the same authenticated channel as real commands.
            app.onActivity(a -> {
                a.findViewById(R.id.sound).performClick();
                assertTrue(a.findViewById(R.id.live_modes).isShown());
                a.findViewById(R.id.mode_plan).performClick();
                a.findViewById(R.id.orb).performClick();
            });
            waitFor(app, a -> a.findViewById(R.id.task_panel).isShown()
                    && ((TextView) a.findViewById(R.id.task_detail)).getText().toString().contains("Выключить")
                    && !a.findViewById(R.id.task_controls).isShown(), "preview without shutdown");
            app.onActivity(a -> {
                assertNull(dialog(a));
                assertTrue(a.findViewById(R.id.mode_plan).isSelected());
                assertFalse(a.findViewById(R.id.mode_act).isEnabled());
                shot(a, a.getWindow().getDecorView(), "plan.png");
                a.findViewById(R.id.orb).performClick();
            });
            waitFor(app, a -> a.findViewById(R.id.mode_guide).isEnabled(), "stop preview");
            app.onActivity(a -> {
                a.findViewById(R.id.mode_guide).performClick();
                a.findViewById(R.id.orb).performClick();
            });
            waitFor(app, a -> a.findViewById(R.id.task_next).isShown()
                    && ((TextView) a.findViewById(R.id.task_detail)).getText().toString().contains("40"),
                    "guide without changing the volume");
            app.onActivity(a -> {
                assertEquals(a.getString(R.string.task_your_turn), ((TextView) a.findViewById(R.id.state)).getText());
                shot(a, a.getWindow().getDecorView(), "guide.png");
                a.findViewById(R.id.task_pause).performClick();
            });
            waitFor(app, a -> !a.findViewById(R.id.task_next).isShown()
                    && a.getString(R.string.task_paused).contentEquals(((TextView) a.findViewById(R.id.state)).getText())
                    && a.getString(R.string.task_resume).contentEquals(((TextView) a.findViewById(R.id.task_pause)).getText()),
                    "pause current guide");
            app.onActivity(a -> a.findViewById(R.id.task_pause).performClick());
            waitFor(app, a -> a.findViewById(R.id.task_next).isShown(), "resume current guide");
            app.onActivity(a -> a.findViewById(R.id.task_next).performClick());
            waitFor(app, a -> !a.findViewById(R.id.task_panel).isShown()
                    && a.getString(R.string.listen).contentEquals(((TextView) a.findViewById(R.id.state)).getText()),
                    "guide finished and listening");
            app.onActivity(a -> a.findViewById(R.id.orb).performClick());
            waitFor(app, a -> a.findViewById(R.id.mode_act).isEnabled(), "stop guide");
            app.onActivity(a -> {
                a.findViewById(R.id.mode_act).performClick();
                a.findViewById(R.id.sound).performClick();
            });
            app.onActivity(a -> {
                a.findViewById(R.id.once).performClick();
                a.findViewById(R.id.live).performClick();
                assertTrue(a.findViewById(R.id.live).isSelected());
                a.findViewById(R.id.orb).performClick();
            });
            waitFor(app, a -> ((TextView) a.findViewById(R.id.state)).getText()
                    .equals(a.getString(R.string.listen)), "live");
            app.onActivity(a -> a.findViewById(R.id.orb).performClick());
            // Stopping this turn restarts the fixture server. A transient error is expected.
            long end = SystemClock.elapsedRealtime() + 60000;
            AtomicBoolean restored = new AtomicBoolean();
            while (!restored.get() && SystemClock.elapsedRealtime() < end) {
                app.onActivity(a -> restored.set(a.findViewById(R.id.orb).isShown()
                        && "Jarvis-2".contentEquals(((TextView) a.findViewById(R.id.computer)).getText())));
                if (!restored.get()) SystemClock.sleep(250);
            }
            assertTrue("No automatic reconnect after PC restart", restored.get());
            app.onActivity(a -> {
                assertTrue(a.findViewById(R.id.live).isEnabled());
                assertEquals(a.getString(R.string.start), ((TextView) a.findViewById(R.id.state)).getText());
            });
        }

        Endpoint saved = store.load();
        assertNotNull(saved);
        assertFalse(saved.secret.equals(pc.secret));
        assertEquals(pc.fingerprint, saved.fingerprint);
        Link client = new Link(ctx, saved, false, this);
        try {
            client.open();
            assertEquals("", until("ready").getString("token"));
            client.send("listen", "mode", "live", "id", 1);
            until("listening");
            say(client, 5211);
            assertEquals("Громкость 40", until("say").getString("text"));
            until("listening");
            say(client, 5212);
            until("silence");
            assertEquals("Сейчас 12:00", until("say").getString("text"));
            until("listening");
            say(client, 5214);
            JSONObject question = until("confirm");
            assertEquals("Выключить компьютер?", question.getString("text"));
            client.send("answer", "id", 1, "question", question.getString("question"), "yes", true);
            assertTrue(until("result").getBoolean("ok"));
            until("listening");
            client.send("stop", "id", 1);
            until("idle");
        } finally {
            client.close();
            store.forget();
        }
        assertNull(store.load());
    }
}
