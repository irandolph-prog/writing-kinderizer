import unittest

from app import MAX_TWEET_LENGTH, no_rewrite_message, validate_tweet


class TweetValidationTests(unittest.TestCase):
    def test_accepts_text_at_the_character_limit(self):
        self.assertIsNone(validate_tweet("x" * MAX_TWEET_LENGTH))

    def test_rejects_empty_text(self):
        with self.assertRaisesRegex(ValueError, "Enter a tweet"):
            validate_tweet("  ")

    def test_rejects_text_over_the_character_limit(self):
        with self.assertRaisesRegex(ValueError, "280 characters"):
            validate_tweet("x" * (MAX_TWEET_LENGTH + 1))

    def test_no_rewrite_explains_when_generation_fails(self):
        self.assertIn(
            "No rewrite candidates",
            no_rewrite_message("no_candidates_generated"),
        )


if __name__ == "__main__":
    unittest.main()
