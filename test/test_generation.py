"""Check causal cache, independent output switches and user input."""

import json
from pathlib import Path
import subprocess
import unittest


class Generation(unittest.TestCase):
    def test_incremental(self):
        text = "~我愛你，你愛我。" * 10 + "".join(json.loads(Path("build/config.json").read_text())["vocab"])
        prompts = [text[:n] for n in (1, 64, 128, 129, 193, 245)] + ["~今夜月月月月夜"]
        for mode in ("exact", "corrected", "intertwined", "discrete"):
            with self.subTest(mode=mode):
                cmd = ["build/daughter", "--mode", mode]
                batch = subprocess.check_output([*cmd, "--check", *prompts])
                steps = subprocess.check_output([*cmd, "--check-steps", *prompts])
                self.assertTrue(batch == steps)

    def test_ablation(self):
        result = subprocess.check_output(
            ["build/daughter", "--mode", "exact", "--length", "0"],
            input="/compare 夢裏我還有多\n/ablate 夢裏我還有多\n/quit\n", text=True
        )
        rows = [line.removeprefix("> ") for line in result.splitlines() if " TV " in line]
        self.assertEqual(len(rows), 10)
        self.assertEqual([line.split()[1] for line in rows[4:]],
                         ["exact", "intertwined", "evidence", "pointer", "decoder", "discrete"])
        for i, j in [(0, 4), (2, 5), (3, 9)]:
            self.assertEqual(rows[i], rows[j].split("   copy")[0])
        for line in rows[4:]:
            fields = line.split()
            self.assertAlmostEqual(float(fields[-3][:-1]) + float(fields[-1][:-1]), 100, places=2)
        shares = [line.split("copy")[1].split("%")[0] for line in rows[6:]]
        self.assertEqual(shares[0], shares[1])
        self.assertEqual(shares[2], shares[3])
        self.assertEqual(len({line.split(" TV ")[1].split()[0] for line in rows[6:10]}), 4)

    def test_options(self):
        cmd = ["build/daughter", "--seed", "0", "--mode", "exact",
               "--temperature", "0.6", "--length", "200", "春"]
        first = subprocess.check_output(cmd)
        self.assertEqual(first, subprocess.check_output(cmd))
        self.assertEqual(len(first.decode()), 202)
        for flag, value in [("--length", "-1"), ("--seed", "x"), ("--temperature", "nan"),
                            ("--temperature", "0"), ("--temperature", "1oops")]:
            self.assertNotEqual(subprocess.run(["build/daughter", flag, value],
                                              capture_output=True).returncode, 0)

    def test_invalid_text(self):
        invalid = [b"\xc0\x80", b"\x80", b"\xe0\x80\x80", b"\xf0\x9f",
                   b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"x\0y"]
        result = subprocess.check_output(["build/daughter", "--length", "0"],
                                         input=b"\n".join(invalid) + "\n春🙂\n/quit\n".encode())
        self.assertEqual(result.count(b"Invalid UTF-8"), len(invalid))
        self.assertIn("春🙂".encode(), result)
        self.assertNotEqual(subprocess.run(["build/daughter", b"\xc2"],
                                          capture_output=True).returncode, 0)

    def test_descriptors(self):
        output = subprocess.check_output(
            ["build/daughter"], text=True,
            input="/descriptors 26\n/descriptors 琴\n/descriptors 128\n/quit\n",
        )
        self.assertIn("唱聲歌音喚樂聞戲曲詩弦響琴", output)
        self.assertIn("Positive coordinates for 琴 26", output)
        self.assertIn("弦 0.764", output)
        self.assertIn("one vocabulary character", output)

    def test_triple_pointer(self):
        output = subprocess.check_output(
            ["build/daughter"], text=True,
            input="/inspect 月月\n/inspect 月月月\n/inspect 月月月夜\n/ablate 月月月\n/quit\n",
        )
        self.assertEqual(output.count("Learned pointer for repeated 月"), 1)
        rows = [line.split(" TV ")[1] for line in output.splitlines() if " TV " in line]
        # Intertwined uses 24 directions. The discrete fallback still
        # uses the full pointer, with and without decoder correction.
        mass = [float(row.split("copy")[1].split("%")[0]) for row in rows]
        self.assertEqual(mass, [18.04, 16.87, 16.80, 18.73, 16.56, 18.46])
