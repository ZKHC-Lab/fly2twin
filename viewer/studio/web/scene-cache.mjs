// Only inactive scenes live here. The renderer owns the active scene.
export class SceneCache {
  constructor(limit, dispose) { this.limit = limit; this.dispose = dispose; this.entries = new Map(); this.bytes = 0; }
  take(key) {
    const scene = this.entries.get(key);
    if (scene) { this.entries.delete(key); this.bytes -= scene.bytes; }
    return scene;
  }
  put(scene) {
    if (!scene) return;
    const old = this.take(scene.key); if (old && old !== scene) this.dispose(old);
    if (scene.bytes > this.limit) { this.dispose(scene); return; }
    this.entries.set(scene.key, scene); this.bytes += scene.bytes;
    while (this.bytes > this.limit) this.dispose(this.take(this.entries.keys().next().value));
  }
  invalidate(id, revision) {
    for (const [key, scene] of this.entries) if (scene.id === id && scene.revision !== revision) this.dispose(this.take(key));
  }
  clear() { for (const key of [...this.entries.keys()]) this.dispose(this.take(key)); }
}
