package ru.tymaxiss.jarvis;

import static org.junit.Assert.*;

import org.junit.Test;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class SpeechTextTest {
    @Test public void keepsNumbersAndSeparatesSentences() {
        assertEquals(Arrays.asList("Сейчас 12:00.", "Температура 20.5 градуса!", "Ещё?"),
                SpeechText.split(" Сейчас 12:00.\nТемпература 20.5   градуса!  Ещё? "));
    }

    @Test public void handlesEmojiAndSilentReplies() {
        assertEquals(Collections.singletonList("Готово!"), SpeechText.split("Готово! 🔊"));
        assertEquals(Collections.singletonList("Один два"),
                SpeechText.split("Один🛰два"));
        assertTrue(SpeechText.split("... \n🔇 **").isEmpty());
    }

    @Test public void longRepliesKeepEveryWordAndBoundEachInference() {
        String text = String.join(" ", Collections.nCopies(300, "Подтверждаю"));
        List<String> parts = SpeechText.split(text);
        assertEquals(text, String.join(" ", parts));
        assertTrue(parts.stream().allMatch(s -> s.length() <= 100));
        String word = String.join("", Collections.nCopies(3500, "а"));
        List<String> chunks = SpeechText.split(word);
        assertEquals(word, String.join("", chunks));
        assertEquals(35, chunks.size());
    }
}
