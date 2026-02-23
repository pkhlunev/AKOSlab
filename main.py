import threading
import numpy as np
from queue import Queue
from dataclasses import dataclass
from PIL import Image
from typing import Tuple
import os
import time


@dataclass
class ImageChunk:
    filename: str
    x: int
    y: int
    width: int
    height: int
    pixels: np.ndarray


@dataclass
class ProcessedImageChunk:
    filename: str
    x: int
    y: int
    pixels: np.ndarray


class ImageChunkConsumer:
    def __init__(self, task_queue: Queue, result_queue: Queue, consumer_id: int):
        self.task_queue = task_queue
        self.result_queue = result_queue
        self.consumer_id = consumer_id

    def run(self) -> None:
        while True:
            chunk = self.task_queue.get()
            if chunk is None:
                self.task_queue.task_done()
                break
            inverted = 255 - chunk.pixels
            processed = ProcessedImageChunk(chunk.filename, chunk.x, chunk.y, inverted)
            self.result_queue.put(processed)
            self.task_queue.task_done()


class MultiImageResultCollector:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self._images = {}
        self._lock = threading.Lock()
        os.makedirs(output_dir, exist_ok=True)

    def register_image(self, filename: str, shape: Tuple[int, ...], total_chunks: int):
        with self._lock:
            array = np.zeros(shape, dtype=np.uint8)
            self._images[filename] = [array, total_chunks, 0]

    def add_chunk(self, processed: ProcessedImageChunk):
        filename = processed.filename
        with self._lock:
            if filename not in self._images:
                return
            array, total, received = self._images[filename]
            h, w = processed.pixels.shape[:2]
            array[processed.y:processed.y + h, processed.x:processed.x + w] = processed.pixels
            received += 1
            if received == total:
                del self._images[filename]
                self._save_image(filename, array)
            else:
                self._images[filename][2] = received

    def _save_image(self, filename: str, array: np.ndarray):
        out_path = os.path.join(self.output_dir, filename)
        Image.fromarray(array).save(out_path)

    def run(self, result_queue: Queue):
        while True:
            processed = result_queue.get()
            if processed is None:
                result_queue.task_done()
                break
            self.add_chunk(processed)
            result_queue.task_done()


def produce_tasks(input_dir: str, task_queue: Queue, collector: MultiImageResultCollector, chunk_size: int):
    extensions = ('.jpg', '.jpeg')
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(extensions)]

    for filename in files:
        filepath = os.path.join(input_dir, filename)
        img = Image.open(filepath).convert('RGB')
        img_array = np.array(img)
        height, width = img_array.shape[:2]

        chunks_x = (width + chunk_size - 1) // chunk_size
        chunks_y = (height + chunk_size - 1) // chunk_size
        total_chunks = chunks_x * chunks_y

        collector.register_image(filename, img_array.shape, total_chunks)

        for y in range(0, height, chunk_size):
            for x in range(0, width, chunk_size):
                chunk_h = min(chunk_size, height - y)
                chunk_w = min(chunk_size, width - x)
                pixels = img_array[y:y + chunk_h, x:x + chunk_w].copy()
                chunk = ImageChunk(filename, x, y, chunk_w, chunk_h, pixels)
                task_queue.put(chunk)


def main(input_dir: str, output_dir: str, num_consumers: int, chunk_size: int):
    task_queue = Queue(maxsize=100)
    result_queue = Queue(maxsize=100)

    collector = MultiImageResultCollector(output_dir)

    collector_thread = threading.Thread(target=collector.run, args=(result_queue,))
    collector_thread.start()


    consumers = [ImageChunkConsumer(task_queue, result_queue, i) for i in range(num_consumers)]
    consumer_threads = []
    for c in consumers:
        t = threading.Thread(target=c.run)
        t.start()
        consumer_threads.append(t)

    produce_tasks(input_dir, task_queue, collector, chunk_size)

    for _ in range(num_consumers):
        task_queue.put(None)

    for t in consumer_threads:
        t.join()
    task_queue.join()

    result_queue.put(None)
    collector_thread.join()
    result_queue.join()


if __name__ == "__main__":
    start_time = time.perf_counter()
    input_dir = "input"
    output_dir = "output"
    num_consumers = os.cpu_count()
    chunk_size = 1024
    main(input_dir, output_dir, num_consumers, chunk_size)
    elapsed = time.perf_counter() - start_time

    print(f"Took: {elapsed:.2f} seconds")
