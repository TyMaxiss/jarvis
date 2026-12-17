package ru.tymaxiss.jarvis;

import com.k2fsa.sherpa.onnx.GeneratedAudio;

import org.json.JSONObject;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Base64;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.function.IntConsumer;

/** One authenticated reply. Only the speech worker asks for audio, one bounded packet at a time. */
final class RemoteVoice {
    private static final JSONObject STOP = new JSONObject();
    private final ArrayBlockingQueue<JSONObject> packets = new ArrayBlockingQueue<>(1);
    private final IntConsumer request;
    final int number;

    RemoteVoice(int number, IntConsumer request) {
        this.number = number;
        this.request = request;
    }

    void receive(JSONObject packet) {
        if (packet.optInt("utterance") == number) packets.offer(packet);
    }

    void cancel() {
        packets.clear();
        packets.offer(STOP);
    }

    // A provider error may follow a successfully played sentence. Only read the remainder locally.
    String play(Playback output, float volume) throws IOException {
        int part = 0;
        while (!output.cancelled()) {
            JSONObject packet = next(part++, output);
            if (packet == STOP) break;
            if (packet.has("fallback")) return packet.optString("fallback");
            int rate = packet.optInt("hz");
            int frames = packet.optInt("frames");
            if (rate < 8000 || rate > 48000 || frames <= 0 || frames > rate * 60) {
                throw new IOException("Invalid speech format");
            }
            float[] samples = new float[frames];
            int pos = 0;
            while (true) {
                if (packet.optInt("hz") != rate || packet.optInt("frames") != frames) {
                    throw new IOException("Speech format changed within a sentence");
                }
                byte[] pcm = Base64.getDecoder().decode(packet.optString("pcm"));
                if (pcm.length == 0 || pcm.length > 32768 || (pcm.length & 1) != 0
                        || pcm.length / 2 > frames - pos) throw new IOException("Invalid PCM");
                ByteBuffer input = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN);
                while (input.hasRemaining()) samples[pos++] = input.getShort() / 32768f;
                if (pos == frames) break;
                if (packet.optBoolean("end")) throw new IOException("Truncated speech");
                packet = next(part++, output);
                if (packet == STOP) return "";
            }
            output.play(new GeneratedAudio(samples, rate), volume);
            if (packet.optBoolean("end")) break;
        }
        return "";
    }

    private JSONObject next(int part, Playback output) throws IOException {
        if (output.cancelled()) return STOP;
        request.accept(part);
        try {
            JSONObject packet = packets.poll(75, TimeUnit.SECONDS);
            if (packet == STOP || output.cancelled()) return STOP;
            if (packet == null || packet.optInt("part", -1) != part) {
                throw new IOException("Missing speech packet");
            }
            return packet;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException(e);
        }
    }
}
