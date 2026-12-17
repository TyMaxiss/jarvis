package ru.tymaxiss.jarvis;

import static org.junit.Assert.*;

import org.junit.Test;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;

public class FramesTest {
    @Test public void fixedBlockIsBigEndianHeaderWithLittleEndianPcm() {
        short[] mic = new short[512];
        mic[0] = 0x1234;
        mic[511] = -2;
        byte[] bytes = Frames.audio(0x10203040, mic);
        mic[0] = 0;
        assertEquals(1029, bytes.length);
        assertEquals(1, bytes[0]);
        assertEquals(0x10203040, ByteBuffer.wrap(bytes).getInt(1));
        assertEquals(0x34, bytes[5]);
        assertEquals(0x12, bytes[6]);
        assertEquals(-2, bytes[1027]);
        assertEquals(-1, bytes[1028]);
        assertThrows(IllegalArgumentException.class, () -> Frames.audio(-1, mic));
        assertThrows(IllegalArgumentException.class, () -> Frames.audio(1, new short[2048]));
    }

    @Test public void sizeUsesUtf8BytesAndMalformedFramesAreRejected() throws IOException {
        String reply = "{\"text\":\"Сейчас 12:00\"}";
        byte[] text = reply.getBytes(StandardCharsets.UTF_8);
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        DataOutputStream out = new DataOutputStream(buffer);
        Frames.write(out, text);
        assertEquals(text.length, ByteBuffer.wrap(buffer.toByteArray()).getInt());
        assertEquals(reply, Frames.read(new DataInputStream(new ByteArrayInputStream(buffer.toByteArray()))));
        for (int length : new int[]{0, -1, 65537, Integer.MAX_VALUE, 14}) {
            byte[] data = ByteBuffer.allocate(4).putInt(length).array();
            assertThrows(IOException.class, () -> Frames.read(new DataInputStream(new ByteArrayInputStream(data))));
        }
        assertThrows(IOException.class, () -> Frames.write(out, new byte[4097]));
    }
}
