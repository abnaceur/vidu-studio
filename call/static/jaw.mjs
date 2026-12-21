// Sample the lower face on the head's precomputed registration grid. The
// cheeks move farther across the picture than the chin during a turn.
// A 16 px mesh keeps their contours aligned without a separate GPU context.
const cell = 16
const step = 1 / cell
const units = 1 / 5

// Two color channels per multiply. Fractional addresses have 1/16 px
// precision, so the four integer weights sum to 256 and never overflow a
// channel's 16-bit lane. Reading and writing packed pixels avoids per-channel
// clamping and allocation in the animation loop.
const lanes = 0x00ff00ff
const rounding = 0x00800080
export function register(source, target, grid, width, height) {
  const src = new Uint32Array(source.buffer, source.byteOffset, width*height)
  const dst = new Uint32Array(target.buffer, target.byteOffset, width*height)
  const row = (width / cell + 1) * 2
  const lastX = (width-1)*cell, lastY = (height-1)*cell
  for (let y = 0; y < height; y++) {
    const v = (y % cell) * step
    let a = Math.floor(y / cell) * row
    let x0 = (grid[a] * (1-v) + grid[a+row] * v) * units
    let y0 = (grid[a+1] * (1-v) + grid[a+row+1] * v) * units
    let out = y * width
    for (let col = 0; col < width; col += cell) {
      a += 2
      const x1 = (grid[a] * (1-v) + grid[a+row] * v) * units
      const y1 = (grid[a+1] * (1-v) + grid[a+row+1] * v) * units
      const dx = x1-x0+cell, dy = y1-y0
      let sx = cell*(col+x0)+.5, sy = cell*(y+y0)+.5
      for (let i = 0; i < cell; i++, sx += dx, sy += dy, out++) {
        if (sx < 0 || sx >= lastX || sy < 0 || sy >= lastY) {
          dst[out] = 0
          continue
        }
        const ref = (sy >> 4) * width + (sx >> 4)
        const fx = sx & 15, fy = sy & 15
        const tl = (16-fx)*(16-fy), tr = fx*(16-fy), bl = (16-fx)*fy, br = fx*fy
        const p = src[ref], q = src[ref+1], r = src[ref+width], s = src[ref+width+1]
        const rb = (p&lanes)*tl + (q&lanes)*tr + (r&lanes)*bl + (s&lanes)*br
        const ga = ((p>>>8)&lanes)*tl + ((q>>>8)&lanes)*tr + ((r>>>8)&lanes)*bl + ((s>>>8)&lanes)*br
        dst[out] = (((rb+rounding)>>>8)&lanes) | ((ga+rounding)&~lanes)
      }
      x0 = x1
      y0 = y1
    }
  }
}

function surface(width, height) {
  const canvas = document.createElement("canvas")
  canvas.width = width
  canvas.height = height
  return canvas.getContext("2d", {willReadFrequently: true})
}

export class JawAtlas {
  constructor(image) {
    if (!image) {
      this.tiles = []
      return
    }
    // A CPU-backed atlas avoids texture-size limits on older graphics cards.
    // The only surface sent to the compositor is one small, registered tile.
    this.sheet = surface(image.width, image.height)
    this.sheet.drawImage(image, 0, 0)
    image.close()
  }

  // The private cache holds complete, unmodified RGBA tiles in speaking
  // order. Form views into each download without copying an entire sheet.
  add(buffer, {width, height, midpoints}, opening) {
    const [w,h,count] = new Uint32Array(buffer, 0, 3)
    const size = width*height*4, offset = 12 + 4*count
    if (w !== width || h !== height || !count || count > midpoints.length ||
        buffer.byteLength !== offset + count*size) throw Error("Invalid speech poses")
    const ids = new Uint32Array(buffer, 12, count)
    const next = this.tiles.slice()
    for (let i = 0; i < count; i++) {
      const id = ids[i]
      if (id >= midpoints.length || next[id]) throw Error("Unknown speech pose")
      next[id] = new Uint8ClampedArray(buffer, offset+i*size, size)
    }
    if (midpoints.some((edges,id) => !next[id] && (!opening || Object.keys(edges).length))) {
      throw Error("Incomplete speech poses")
    }
    this.tiles = next
  }

  sample(id, grid, {width, height, cols}) {
    if (!this.patch) {
      this.patch = surface(width, height)
      this.frame = this.patch.createImageData(width, height)
    }
    if (this.tiles) {
      this.pixels = this.tiles[id] ?? this.tiles[0]
    } else if (this.id !== id) {
      const x = id % cols * width, y = Math.floor(id / cols) * height
      this.pixels = this.sheet.getImageData(x, y, width, height).data
      this.id = id
    }
    register(this.pixels, this.frame.data, grid, width, height)
    this.patch.putImageData(this.frame, 0, 0)
    return this.patch.canvas
  }
}
