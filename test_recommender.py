import unittest

from recommender import (
    load_data,
    build_model,
    recommend
)


df = load_data()

vectors = build_model(df)


class TestRecommendation(unittest.TestCase):

    def test_dataset(self):

        self.assertGreater(len(df), 0)

    def test_recommendation_count(self):

        result = recommend(
            "Interstellar", df, vectors
        )

        self.assertEqual(len(result), 5)

    def test_unknown_movie(self):

        result = recommend(
            "Unknown Movie", df, vectors
        )

        self.assertEqual(result, [])

    def test_original_movie_excluded(self):

        result = recommend(
            "Interstellar", df, vectors
        )

        titles = [item["title"] for item in result]

        self.assertNotIn("Interstellar", titles)


if __name__ == "__main__":
    unittest.main()