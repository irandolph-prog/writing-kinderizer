"""Simple Streamlit interface for the Writing Kinderizer."""

import json
from pathlib import Path

MAX_TWEET_LENGTH = 280


def validate_tweet(text):
    if not isinstance(text, str):
        raise ValueError("Text must be a string.")
    if not text.strip():
        raise ValueError("Enter a tweet to kinderize.")
    if len(text) > MAX_TWEET_LENGTH:
        raise ValueError(f"Tweets must be {MAX_TWEET_LENGTH} characters or fewer.")


def no_rewrite_message(reason):
    messages = {
        "no_usable_kind_attributes": (
            "I couldn't find suitable kind-language examples for this tweet."
        ),
        "no_candidates_generated": (
            "No rewrite candidates could be generated for this tweet."
        ),
    }
    return messages.get(reason, "I couldn't verify a suitable rewrite.")


def load_verified_pipeline():
    from gst.classifier_artifacts import _sha256, load_classifiers
    from gst.del_ret_gen import DeleteRetrieveGenerate
    from gst.quality import (
        CandidateVerifier,
        CausalLanguageModelFluencyScorer,
        TransformerEntailmentScorer,
    )
    from gst.train_generator import load_saved_rows
    from gst.verified_style_transfer import (
        HuggingFaceCandidateGenerator,
        StyleTransferPipeline,
    )

    data_path = Path("data/raw/toxic-tweets.csv")
    classifier_dir = Path("data/gst-classifiers-paradetox")
    generator_dir = Path("data/gst-generator-paradetox-v2")
    classifier_metadata_path = classifier_dir / "metadata.json"
    with classifier_metadata_path.open(encoding="utf-8") as source:
        classifier_metadata = json.load(source)
    with (generator_dir / "metadata.json").open(encoding="utf-8") as source:
        generator_metadata = json.load(source)

    if generator_metadata["classifier_metadata_sha256"] != _sha256(
        classifier_metadata_path
    ):
        raise ValueError("generator checkpoint uses different classifier metadata")
    if generator_metadata["classifier_sha256"] != classifier_metadata["sha256"]:
        raise ValueError("generator checkpoint classifier checksums do not match")
    if generator_metadata["split"] != classifier_metadata["split"]:
        raise ValueError("generator and classifier split provenance do not match")

    rows = load_saved_rows(data_path, classifier_metadata["split"])
    kind_training = [
        row["tweet"] for _, row in rows["train"] if row["Toxicity"] == "0"
    ]
    kind_validation = [
        row["tweet"] for _, row in rows["validation"] if row["Toxicity"] == "0"
    ]
    gate, deletion_classifier = load_classifiers(classifier_dir)
    deletion_settings = generator_metadata["settings"]["deletion"]
    retriever = DeleteRetrieveGenerate(deletion_classifier, toxic_label=1)
    retriever.fit_retrieval(kind_training, **deletion_settings)

    fluency = CausalLanguageModelFluencyScorer.from_pretrained("distilgpt2")
    fluency_limit = fluency.calibrate(kind_validation, percentile=95)
    verifier = CandidateVerifier(
        deletion_classifier,
        TransformerEntailmentScorer.from_pretrained(),
        fluency,
        min_entailment=0.65,
        max_fluency_loss=fluency_limit,
    )
    generators = [
        HuggingFaceCandidateGenerator.from_pretrained(
            str(generator_dir / "best"), mode="g-gst"
        ),
        HuggingFaceCandidateGenerator.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", mode="instruction"
        ),
    ]
    return StyleTransferPipeline(
        gate,
        retriever,
        generators,
        verifier,
        deletion_settings=deletion_settings,
    )


def main():
    import streamlit as st

    st.set_page_config(page_title="Kinderizer", page_icon="🌱", layout="centered")
    st.title("Kinderizer")
    st.caption("Keep your point. Make it kinder, without losing the meaning.")

    with st.form("kinderizer"):
        text = st.text_area(
            "Your tweet",
            placeholder="Write or paste a tweet...",
            max_chars=MAX_TWEET_LENGTH,
            height=150,
            help=f"Up to {MAX_TWEET_LENGTH} characters.",
        )
        st.caption(f"{len(text)} / {MAX_TWEET_LENGTH}")
        submitted = st.form_submit_button("Kinderize", type="primary", use_container_width=True)

    if not submitted:
        return

    try:
        validate_tweet(text)
    except ValueError as error:
        st.error(str(error))
        return

    @st.cache_resource
    def get_pipeline():
        return load_verified_pipeline()

    try:
        result = get_pipeline().transfer(text)
    except FileNotFoundError as error:
        st.error(f"Kinderizer model files are missing: {error}")
        st.info("Set up the model artifacts using the instructions in README.md.")
        return
    except OSError as error:
        st.error(f"A required model could not be loaded: {error}")
        return

    if result.status == "no_rewrite":
        st.warning(no_rewrite_message(result.reason))
        st.caption("The original text was not returned as a successful rewrite.")
        return
    if result.status == "passed_through":
        st.success("Already kind — your text is unchanged.")
    elif result.status == "best_effort":
        st.warning(
            "BEST-EFFORT REWRITE — this did not pass all quality checks. It may be "
            "incoherent, change your meaning, or still be unkind. Review carefully "
            "before sharing."
        )
        output_label = "Best-effort output (not verified)"
    else:
        st.success("Rewrite passed the meaning, fluency, and kindness checks.")
        output_label = "Verified rewrite"
    if result.status == "passed_through":
        output_label = "Output"
    st.text_area(output_label, value=result.text, height=150, disabled=True)
    st.caption(f"{len(result.text)} / {MAX_TWEET_LENGTH} characters")
    if len(result.text) > MAX_TWEET_LENGTH:
        st.warning("This rewrite exceeds the 280-character tweet limit.")


if __name__ == "__main__":
    main()
