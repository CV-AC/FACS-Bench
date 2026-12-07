import pandas as pd
from pathlib import Path


class AnnotationLoader:
    """
    Load AU intensity annotations for each dataset.

    DISFA:
      File: labels/{subject_id}.csv
      Columns: (unnamed index), Frames, au1, au2, au4, au5, au6, au9,
               au12, au15, au17, au20, au25, au26, Subject
      Frames: 1-indexed → LMDB key = SN001/{Frames-1}.jpg
      Values: 0-5

    BP4D:
      File: labels/intensity.csv (long format)
      Columns: Subject, Video, FrameNo, AU, Intensity
      AUs annotated with intensity: AU06, AU10, AU12, AU14, AU17
      Values: 0-5 (9 = unknown, must be excluded)
      LMDB key: {Subject}/{Video}/{FrameNo}.jpg

    BP4D+:
      Files: AU_INT/{AU}/{subject}_{task}_{AU}.csv
      No header: frame_no, intensity
      Values: 0-5
      LMDB key: {subject}/{task}/{frame_no}.jpg
    """

    _DISFA_AU_COLS = {
        "AU1": "au1", "AU2": "au2", "AU4": "au4", "AU5": "au5",
        "AU6": "au6", "AU9": "au9", "AU12": "au12", "AU15": "au15",
        "AU17": "au17", "AU20": "au20", "AU25": "au25", "AU26": "au26",
    }

    def load_disfa_subject(
        self,
        subject_id: str,
        annotation_dir: str,
    ) -> pd.DataFrame:
        """
        Returns DataFrame indexed by lmdb_frame_idx (0-indexed).
        Columns: au1, au2, au4, au5, au6, au9, au12, au15, au17, au20, au25, au26
        """
        path = Path(annotation_dir) / f"{subject_id}.csv"
        df = pd.read_csv(path)
        au_cols = list(self._DISFA_AU_COLS.values())
        df = df[["Frames"] + au_cols].copy()
        df["lmdb_idx"] = df["Frames"] - 1
        df = df.set_index("lmdb_idx")[au_cols]
        return df

    def load_bp4dplus_subject_au(
        self,
        subject_id: str,
        au_key: str,
        au_int_dir: str,
    ) -> dict[str, pd.DataFrame]:
        """
        Load all task-level CSVs for one subject+AU from BP4D+.
        Returns: {task_id: DataFrame(index=frame_no, columns=["intensity"])}
        """
        # AU_INT subdirs are zero-padded ("AU06"), but callers pass AU_WITH_INTENSITY /
        # AU_SOURCES keys ("AU6") — normalize so "AU6" resolves to the real directory.
        dirname = self.au_to_column("bp4dplus", au_key)
        au_dir = Path(au_int_dir) / dirname
        results = {}
        for csv_file in sorted(au_dir.glob(f"{subject_id}_*.csv")):
            stem = csv_file.stem  # e.g. "F001_T1_AU06"
            task_id = stem.split("_")[1]  # "T1"
            df = pd.read_csv(csv_file, header=None, names=["frame_no", "intensity"])
            df = df.set_index("frame_no")
            results[task_id] = df
        return results

    @staticmethod
    def au_to_column(dataset: str, au_key: str) -> str:
        num = au_key.replace("AU", "")
        if dataset == "disfa":
            return f"au{num}"
        else:
            return f"AU{num.zfill(2)}"
