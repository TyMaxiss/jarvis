package ru.tymaxiss.jarvis;

import java.util.ArrayList;
import java.util.List;

/** Bound the time spent in a single non-interruptible native inference. */
final class SpeechText {
    private static final int LIMIT = 100;

    static List<String> split(String text) {
        // This JNI version expects BMP text. Keep the original, including emoji, on screen.
        String clean = text.replaceAll("[^\\x20-\\uFFFF]|[\\p{Cs}\\p{Cf}]", " ")
                .replaceAll("\\s+", " ").trim();
        List<String> parts = new ArrayList<>();
        int start = 0;
        while (start < clean.length()) {
            int end = Math.min(start + LIMIT, clean.length());
            int space = -1;
            for (int i = start + 1; i < end; i++) {
                if (clean.charAt(i) != ' ') continue;
                space = i;
                if (".!?…".indexOf(clean.charAt(i - 1)) >= 0) {
                    end = i;
                    break;
                }
            }
            if (end < clean.length() && clean.charAt(end) != ' ' && space > start) end = space;
            String part = clean.substring(start, end);
            if (part.codePoints().anyMatch(Character::isLetterOrDigit)) parts.add(part);
            start = end;
            if (start < clean.length() && clean.charAt(start) == ' ') start++;
        }
        return parts;
    }

    private SpeechText() {}
}
