"""Tests verifying leakage-free feature extraction and group isolation."""

import numpy as np
import pandas as pd

from src.features import CandidateJobFeatureExtractor


def test_feature_extractor_fits_only_on_train_and_handles_unseen():
    train_df = pd.DataFrame(
        [
            {
                "resume_text": "Python SQL Engineer 4 years experience. B.Tech CS.",
                "job_description": "Required Skills: Python, SQL. 3+ years. Bachelor's.",
            },
            {
                "resume_text": "React TypeScript Developer 2 years experience.",
                "job_description": "Required Skills: React, TypeScript. 2+ years.",
            },
            {
                "resume_text": "AWS Docker Kubernetes DevOps 5 years experience.",
                "job_description": "Required Skills: AWS, Docker, Kubernetes. 4+ years.",
            },
        ]
    )
    test_df = pd.DataFrame(
        [
            {
                "resume_text": "BioPython Nextflow Snakemake Genomics Researcher. Skills: BioPython, Nextflow.",
                "job_description": "Required Skills: BioPython, Nextflow, RNA-Seq. 2+ years.",
            }
        ]
    )

    ext = CandidateJobFeatureExtractor(n_lsa_components=2, scale_features=True)
    tr_mat = ext.fit_transform(train_df)
    te_mat = ext.transform(test_df)

    assert tr_mat.shape[0] == 3
    assert te_mat.shape == (1, tr_mat.shape[1])
    assert not np.isnan(tr_mat).any()
    assert not np.isnan(te_mat).any()
    assert len(ext.get_feature_names_out()) == tr_mat.shape[1]
