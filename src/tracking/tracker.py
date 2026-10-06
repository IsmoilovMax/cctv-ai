import time


class Track:

    def __init__(self, track_id, bbox):

        self.id = track_id
        self.bbox = bbox

        self.last_seen = time.monotonic()
        self.last_analysis = 0

        self.age = None
        self.gender = None

        self.embedding = None


class Tracker:

    def __init__(
        self,
        iou_threshold=0.25,
        track_timeout=3.0,
        reid_timeout=600.0,
        reid_threshold=0.55,
    ):

        self.iou_threshold = iou_threshold
        self.track_timeout = track_timeout
        self.reid_timeout = reid_timeout
        self.reid_threshold = reid_threshold

        self.tracks = {}
        self.lost_tracks = {}

        self.next_track_id = 1

    def calculate_iou(
        self,
        box1,
        box2,
    ):

        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        xa = max(x1, x2)
        ya = max(y1, y2)

        xb = min(
            x1 + w1,
            x2 + w2,
        )

        yb = min(
            y1 + h1,
            y2 + h2,
        )

        intersection_width = max(
            0,
            xb - xa,
        )

        intersection_height = max(
            0,
            yb - ya,
        )

        intersection = intersection_width * intersection_height

        area1 = w1 * h1
        area2 = w2 * h2

        union = area1 + area2 - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    def update(
        self,
        detections,
        reid=None,
    ):

        now = time.monotonic()

        used_tracks = set()
        used_lost_ids = set()

        for detection in detections:

            bbox = detection["bbox"]
            embedding = detection["embedding"]

            # -------------------------------------------------
            # 1. Try normal IoU tracking
            # -------------------------------------------------

            best_track = None
            best_iou = 0.0

            for track_id, track in self.tracks.items():

                if track_id in used_tracks:
                    continue

                iou = self.calculate_iou(
                    bbox,
                    track.bbox,
                )

                if iou > best_iou:
                    best_iou = iou
                    best_track = track

            if best_track is not None and best_iou >= self.iou_threshold:

                track = best_track

                track.bbox = bbox
                track.last_seen = now

                if embedding is not None:
                    track.embedding = embedding

                used_tracks.add(track.id)

                continue

            # -------------------------------------------------
            # 2. IoU failed → try ReID with active tracks
            # -------------------------------------------------

            # reid_active_match = None

            # if reid is not None and embedding is not None:

            #     best_similarity = -1.0
            #     best_active_track = None

            #     for track_id, track in self.tracks.items():

            #         if track_id in used_tracks:
            #             continue

            #         if track.embedding is None:
            #             continue

            #         similarity = reid.similarity(
            #             embedding,
            #             track.embedding,
            #         )

            #         if similarity > best_similarity:

            #             best_similarity = similarity
            #             best_active_track = track

            #     if (
            #         best_active_track is not None
            #         and best_similarity >= self.reid_threshold
            #     ):

            #         reid_active_match = (
            #             best_active_track,
            #             best_similarity,
            #         )

            # if reid_active_match is not None:

            #     track, similarity = reid_active_match

            #     track.bbox = bbox
            #     track.last_seen = now
            #     track.embedding = embedding

            #     used_tracks.add(track.id)

            #     print(
            #         f"ReID matched active "
            #         f"ID {track.id} "
            #         f"(similarity: "
            #         f"{similarity:.3f})"
            #     )

            #     continue

            # -------------------------------------------------
            # 3. Active tracking failed → try lost tracks
            # -------------------------------------------------

            reid_match = None

            if reid is not None and embedding is not None:

                reid_match = self.find_reid_match(
                    embedding,
                    reid,
                    used_lost_ids,
                )

            if reid_match is not None:

                track_id, similarity = reid_match

                track = self.restore_track(
                    track_id,
                    bbox,
                    embedding,
                )

                if track is not None:

                    used_tracks.add(track.id)
                    used_lost_ids.add(track.id)

                    print(
                        f"ReID restored "
                        f"ID {track.id} "
                        f"(similarity: "
                        f"{similarity:.3f})"
                    )

                    continue

            # -------------------------------------------------
            # 4. No match → create new ID
            # -------------------------------------------------

            track = Track(
                self.next_track_id,
                bbox,
            )

            track.embedding = embedding

            self.tracks[self.next_track_id] = track

            used_tracks.add(self.next_track_id)

            self.next_track_id += 1

        self.remove_old_tracks(now)

        return self.tracks

    def remove_old_tracks(
        self,
        now,
    ):

        old_tracks = []

        for track_id, track in self.tracks.items():

            if now - track.last_seen > self.track_timeout:
                old_tracks.append(track_id)

        for track_id in old_tracks:

            track = self.tracks.pop(track_id)

            if track.embedding is not None:

                self.lost_tracks[track_id] = {
                    "track": track,
                    "lost_at": now,
                }

        self.cleanup_lost_tracks(now)

    def cleanup_lost_tracks(
        self,
        now,
    ):

        expired_ids = []

        for track_id, data in self.lost_tracks.items():

            lost_at = data["lost_at"]

            if now - lost_at > self.reid_timeout:
                expired_ids.append(track_id)

        for track_id in expired_ids:

            del self.lost_tracks[track_id]

    def find_reid_match(
        self,
        embedding,
        reid,
        used_lost_ids=None,
    ):

        if embedding is None:
            return None

        if used_lost_ids is None:
            used_lost_ids = set()

        best_track_id = None
        best_similarity = -1.0

        for track_id, data in self.lost_tracks.items():

            if track_id in used_lost_ids:
                continue

            track = data["track"]

            if track.embedding is None:
                continue

            similarity = reid.similarity(
                embedding,
                track.embedding,
            )

            if similarity > best_similarity:

                best_similarity = similarity
                best_track_id = track_id

        if best_track_id is not None and best_similarity >= self.reid_threshold:

            return (
                best_track_id,
                best_similarity,
            )

        return None

    def restore_track(
        self,
        track_id,
        bbox,
        embedding,
    ):

        data = self.lost_tracks.pop(
            track_id,
            None,
        )

        if data is None:
            return None

        track = data["track"]

        track.bbox = bbox
        track.last_seen = time.monotonic()
        track.embedding = embedding

        self.tracks[track_id] = track

        return track
