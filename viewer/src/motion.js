// Activity predicate shared by the render loop. The idle detector may only stop
// the animation loop when no navigation input is held, residual velocity has
// decayed, no scripted motion is running and the camera is not moving.
export const NAVIGATION_KEYS = [
  "KeyW", "KeyA", "KeyS", "KeyD", "KeyR", "KeyF",
  "KeyQ", "KeyE", "Space", "ShiftLeft", "ShiftRight",
];

export function hasNavigationInput(keys) {
  for (const code of NAVIGATION_KEYS) if (keys.has(code)) return true;
  return false;
}

export function cameraIsActive({
  keys,
  velocityLengthSq = 0,
  flight = false,
  cruise = false,
  tween = false,
  openingRail = null,
  moved = false,
}) {
  // Holding a movement key is activity even on the very first frame after an
  // idle wake, when dt and the resulting position change are too small to see.
  return hasNavigationInput(keys) ||
    velocityLengthSq > 1e-8 ||
    flight === true ||
    cruise === true ||
    tween === true ||
    openingRail !== null ||
    moved === true;
}
