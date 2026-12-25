//! PP-OCR text detection and recognition example.
//!
//! Without `--det-model`, the input image is recognized as a single text line.
//! With `--det-model`, detection finds text regions, each region is rectified
//! into an upright crop, and the recognition model decodes every crop.
//!
//! Run with `cargo run -p mnnx --example ppocr -- --help` for the full CLI.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use image::imageops::FilterType;
use image::{DynamicImage, ImageDecoder, Rgb, RgbImage};
use mnnx::{Backend, DType, DimensionType, Interpreter, Precision, Session, SessionConfig, inputs};

type AppResult<T> = Result<T, String>;

const DET_MEAN_BGR: [f32; 3] = [0.485, 0.456, 0.406];
const DET_STD_BGR: [f32; 3] = [0.229, 0.224, 0.225];
const MIN_BOX_SIZE: f32 = 3.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BackendArg {
    Cpu,
    Auto,
}

impl BackendArg {
    fn to_mnnx(self) -> Backend {
        match self {
            Self::Cpu => Backend::Cpu,
            Self::Auto => Backend::Auto,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum PrecisionArg {
    Normal,
    High,
    Low,
    LowBf16,
}

impl PrecisionArg {
    fn to_mnnx(self) -> Precision {
        match self {
            Self::Normal => Precision::Normal,
            Self::High => Precision::High,
            Self::Low => Precision::Low,
            Self::LowBf16 => Precision::LowBf16,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::High => "high",
            Self::Low => "low",
            Self::LowBf16 => "low-bf16",
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "ppocr",
    about = "Run PP-OCR text detection and recognition inference with mnnx"
)]
struct Args {
    /// Input image to recognize.
    image: PathBuf,

    /// Text detection `.mnn` model. When set, detected text regions are cropped
    /// and recognized one by one; otherwise the whole image is recognized as a
    /// single line.
    #[arg(long)]
    det_model: Option<PathBuf>,

    /// Text recognition `.mnn` model.
    #[arg(long)]
    rec_model: PathBuf,

    /// Recognition dictionary (one entry per line).
    #[arg(long)]
    dict: PathBuf,

    /// Execution backend.
    #[arg(long, value_enum, default_value_t = BackendArg::Cpu)]
    backend: BackendArg,

    /// Number of worker threads.
    #[arg(long, default_value_t = 4)]
    threads: usize,

    /// Numerical precision mode.
    #[arg(long, value_enum, default_value_t = PrecisionArg::Normal)]
    precision: PrecisionArg,

    /// Longest side of the detection input in pixels (rounded to /32).
    #[arg(long = "det-limit", default_value_t = 960)]
    det_limit: u32,

    /// Probability threshold for the detection bitmap.
    #[arg(long = "det-thresh", default_value_t = 0.3)]
    det_thresh: f32,

    /// Minimum mean probability for a detected box.
    #[arg(long = "det-box-thresh", default_value_t = 0.6)]
    det_box_thresh: f32,

    /// How far to expand (unclip) each detected box.
    #[arg(long = "det-unclip-ratio", default_value_t = 1.5)]
    det_unclip_ratio: f32,

    /// Detection model input tensor name (defaults to the first input).
    #[arg(long = "det-input")]
    det_input: Option<String>,

    /// Detection model output tensor name (defaults to the first output).
    #[arg(long = "det-output")]
    det_output: Option<String>,

    /// Recognition input height in pixels.
    #[arg(long = "rec-height", default_value_t = 48)]
    rec_height: u32,

    /// Maximum recognition input width in pixels. `0` derives an uncapped
    /// width from the image size so long lines are not squashed.
    #[arg(long = "rec-max-width", default_value_t = 0)]
    rec_max_width: u32,

    /// Recognition model input tensor name (defaults to the first input).
    #[arg(long = "rec-input")]
    rec_input: Option<String>,

    /// Recognition model output tensor name (defaults to the first output).
    #[arg(long = "rec-output")]
    rec_output: Option<String>,
}

impl Args {
    fn validate(&self) -> AppResult<()> {
        if self.rec_height == 0 {
            return Err("--rec-height must be positive".into());
        }
        if self.det_model.is_none() {
            return Ok(());
        }
        if self.det_limit < 32 {
            return Err(format!(
                "--det-limit must be at least 32, got {}",
                self.det_limit
            ));
        }
        for (flag, value) in [
            ("--det-thresh", self.det_thresh),
            ("--det-box-thresh", self.det_box_thresh),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(format!("{flag} must be between 0 and 1, got {value}"));
            }
        }
        if !self.det_unclip_ratio.is_finite() || self.det_unclip_ratio < 0.0 {
            return Err(format!(
                "--det-unclip-ratio must be finite and non-negative, got {}",
                self.det_unclip_ratio
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct DetParams {
    threshold: f32,
    box_threshold: f32,
    unclip_ratio: f32,
}

#[derive(Debug, Clone)]
struct Detection {
    quad: Quad,
}

#[derive(Debug)]
struct Recognition {
    text: String,
    confidence: f32,
}

#[derive(Debug)]
struct RecognizedRegion {
    quad: Quad,
    text: String,
    confidence: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Point {
    x: f32,
    y: f32,
}

impl Point {
    const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    fn distance(self, other: Self) -> f32 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }
}

type Quad = [Point; 4];

fn main() -> ExitCode {
    let args = Args::parse();
    let started = Instant::now();
    match run(&args, started) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args, started: Instant) -> AppResult<()> {
    args.validate()?;
    let image = load_rgb_image(&args.image)?;
    let dict = load_dict(&args.dict)?;
    let (image_width, image_height) = image.dimensions();
    let max_width = if args.rec_max_width == 0 {
        args.rec_height
            .saturating_mul(image_width.max(image_height))
    } else {
        args.rec_max_width
    };
    let config = SessionConfig::new()
        .with_backend(args.backend.to_mnnx())
        .with_threads(args.threads)
        .with_precision(args.precision.to_mnnx());

    println!(
        "backend: {}  threads: {}  precision: {}",
        args.backend.name(),
        args.threads,
        args.precision.name()
    );
    println!(
        "image: {} ({}x{})  dict: {} entries",
        args.image.display(),
        image_width,
        image_height,
        dict.len()
    );

    if let Some(det_model) = &args.det_model {
        let mut detector = Detector::open(det_model, args, &config)?;
        let mut recognizer = Recognizer::open(args, &config, dict)?;
        let detection_started = Instant::now();
        let detections = detector.detect(&image)?;
        let detection_duration = detection_started.elapsed();
        let recognition_started = Instant::now();
        let regions = recognize_regions(&mut recognizer, &detections, &image, max_width)?;
        let recognition_duration = recognition_started.elapsed();
        println!(
            "regions: {} detected, {} recognized",
            detections.len(),
            regions.len()
        );
        for (index, region) in regions.iter().enumerate() {
            let corners = region
                .quad
                .iter()
                .map(|point| format!("({:.0},{:.0})", point.x, point.y))
                .collect::<Vec<_>>()
                .join(" ");
            println!(
                "[{}] conf={:.4} box=[{}] {:?}",
                index + 1,
                region.confidence,
                corners,
                region.text
            );
        }
        println!(
            "timings: detection={} recognition={} total={}",
            format_duration(detection_duration),
            format_duration(recognition_duration),
            format_duration(started.elapsed())
        );
    } else {
        let mut recognizer = Recognizer::open(args, &config, dict)?;
        let recognition_started = Instant::now();
        let recognition = recognizer.recognize(&image, max_width)?;
        let recognition_duration = recognition_started.elapsed();
        println!("text: {}", recognition.text);
        println!("confidence: {:.4}", recognition.confidence);
        println!(
            "timings: recognition={} total={}",
            format_duration(recognition_duration),
            format_duration(started.elapsed())
        );
    }
    Ok(())
}

fn format_duration(duration: Duration) -> String {
    format!("{:.2}ms", duration.as_secs_f64() * 1_000.0)
}

fn load_rgb_image(path: &Path) -> AppResult<RgbImage> {
    let reader = image::ImageReader::open(path)
        .map_err(|error| format!("failed to open image '{}': {error}", path.display()))?
        .with_guessed_format()
        .map_err(|error| {
            format!(
                "failed to detect image format '{}': {error}",
                path.display()
            )
        })?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|error| format!("failed to decode image '{}': {error}", path.display()))?;
    let orientation = decoder.orientation().map_err(|error| {
        format!(
            "failed to read image orientation '{}': {error}",
            path.display()
        )
    })?;
    let mut image = DynamicImage::from_decoder(decoder)
        .map_err(|error| format!("failed to decode image '{}': {error}", path.display()))?;
    image.apply_orientation(orientation);
    Ok(image.to_rgb8())
}

fn load_dict(path: &Path) -> AppResult<Vec<String>> {
    let content = fs::read_to_string(path)
        .map_err(|error| format!("failed to read dictionary '{}': {error}", path.display()))?;
    let entries: Vec<String> = content
        .lines()
        .map(|line| line.trim_end_matches('\r').to_owned())
        .collect();
    if entries.is_empty() {
        return Err(format!("dictionary '{}' is empty", path.display()));
    }
    Ok(entries)
}

fn select_tensor_name(
    explicit: Option<&str>,
    names: &[String],
    label: &str,
    flag: &str,
) -> AppResult<String> {
    if names.is_empty() {
        return Err(format!("model declares no {label}s"));
    }
    match explicit {
        Some(name) if names.iter().any(|candidate| candidate == name) => Ok(name.to_owned()),
        Some(name) => Err(format!(
            "model has no {label} '{name}'; available: {names:?}"
        )),
        None => {
            if names.len() > 1 {
                eprintln!(
                    "note: model declares {} {label}s; selecting first '{}' (use {flag} to override)",
                    names.len(),
                    names[0]
                );
            }
            Ok(names[0].clone())
        }
    }
}

struct PreparedInput {
    data: Vec<f32>,
    shape: [i32; 4],
}

fn prepared_input(data: Vec<f32>, width: u32, height: u32) -> AppResult<PreparedInput> {
    let width = i32::try_from(width).map_err(|_| format!("width {width} exceeds i32 range"))?;
    let height = i32::try_from(height).map_err(|_| format!("height {height} exceeds i32 range"))?;
    Ok(PreparedInput {
        data,
        shape: [1, 3, height, width],
    })
}

fn det_resize_dimensions(width: u32, height: u32, limit: u32) -> AppResult<(u32, u32)> {
    if width == 0 || height == 0 {
        return Err(format!("image has zero dimension: {width}x{height}"));
    }
    let max_side = width.max(height);
    let scale = if max_side > limit {
        f64::from(limit) / f64::from(max_side)
    } else {
        1.0
    };
    let round32 = |value: f64| -> AppResult<u32> {
        let pixels = (value / 32.0).round().max(1.0) * 32.0;
        if !pixels.is_finite() || pixels > f64::from(u32::MAX) {
            return Err(format!(
                "detection resize dimension {pixels} is out of range"
            ));
        }
        Ok(pixels as u32)
    };
    Ok((
        round32(f64::from(width) * scale)?,
        round32(f64::from(height) * scale)?,
    ))
}

fn det_preprocess(image: &RgbImage, limit: u32) -> AppResult<PreparedInput> {
    let (width, height) = det_resize_dimensions(image.width(), image.height(), limit)?;
    let resized = image::imageops::resize(image, width, height, FilterType::Triangle);
    let plane = width as usize * height as usize;
    let mut data = vec![0.0_f32; 3 * plane];
    for (offset, pixel) in resized.pixels().enumerate() {
        let Rgb([red, green, blue]) = *pixel;
        for (channel, value) in [blue, green, red].into_iter().enumerate() {
            data[channel * plane + offset] =
                (f32::from(value) / 255.0 - DET_MEAN_BGR[channel]) / DET_STD_BGR[channel];
        }
    }
    prepared_input(data, width, height)
}

fn rec_preprocess(image: &RgbImage, height: u32, max_width: u32) -> AppResult<PreparedInput> {
    let (crop_width, crop_height) = image.dimensions();
    if crop_width == 0 || crop_height == 0 {
        return Err(format!(
            "crop has zero dimension: {crop_width}x{crop_height}"
        ));
    }
    let scaled = f64::from(height) * f64::from(crop_width) / f64::from(crop_height);
    let mut width = scaled.ceil().max(1.0);
    if max_width > 0 {
        width = width.min(f64::from(max_width));
    }
    if !width.is_finite() || width > f64::from(u32::MAX) {
        return Err(format!(
            "computed recognition width {width} is out of range"
        ));
    }
    let width = (width as u32).max(1);
    let resized = image::imageops::resize(image, width, height, FilterType::Triangle);
    let plane = width as usize * height as usize;
    let mut data = vec![0.0_f32; 3 * plane];
    for (offset, pixel) in resized.pixels().enumerate() {
        let Rgb([red, green, blue]) = *pixel;
        for (channel, value) in [blue, green, red].into_iter().enumerate() {
            data[channel * plane + offset] = (f32::from(value) / 255.0 - 0.5) / 0.5;
        }
    }
    prepared_input(data, width, height)
}

fn order_quad(quad: Quad) -> Quad {
    let mut sorted = quad;
    sorted.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let (left_a, left_b) = (sorted[0], sorted[1]);
    let (right_a, right_b) = (sorted[2], sorted[3]);
    let (tl, bl) = if left_a.y <= left_b.y {
        (left_a, left_b)
    } else {
        (left_b, left_a)
    };
    let (tr, br) = if right_a.y <= right_b.y {
        (right_a, right_b)
    } else {
        (right_b, right_a)
    };
    [tl, tr, br, bl]
}

fn quad_dimensions(quad: &Quad) -> (f32, f32) {
    let width = quad[0].distance(quad[1]).max(quad[3].distance(quad[2]));
    let height = quad[0].distance(quad[3]).max(quad[1].distance(quad[2]));
    (width, height)
}

fn quad_origin(quad: &Quad) -> (f32, f32) {
    let x = quad
        .iter()
        .map(|point| point.x)
        .fold(f32::INFINITY, f32::min);
    let y = quad
        .iter()
        .map(|point| point.y)
        .fold(f32::INFINITY, f32::min);
    (x, y)
}

fn polygon_area(quad: &Quad) -> f32 {
    let mut twice_area = 0.0_f32;
    for index in 0..4 {
        let current = quad[index];
        let next = quad[(index + 1) % 4];
        twice_area += current.x * next.y - next.x * current.y;
    }
    (twice_area / 2.0).abs()
}

fn contains_point(quad: &Quad, x: f32, y: f32) -> bool {
    let mut inside = false;
    let mut previous = 3;
    for current in 0..4 {
        let a = quad[current];
        let b = quad[previous];
        if (a.y > y) != (b.y > y) && x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x {
            inside = !inside;
        }
        previous = current;
    }
    inside
}

fn unclip_quad(quad: &Quad, ratio: f32) -> Option<Quad> {
    if !ratio.is_finite() || ratio < 0.0 {
        return None;
    }
    if ratio == 0.0 {
        return Some(*quad);
    }
    let area = polygon_area(quad);
    let perimeter: f32 = (0..4)
        .map(|index| quad[index].distance(quad[(index + 1) % 4]))
        .sum();
    if !area.is_finite() || !perimeter.is_finite() || perimeter <= 1e-6 {
        return None;
    }
    let distance = area * ratio / perimeter;
    let unit = |from: Point, to: Point| {
        let (dx, dy) = (to.x - from.x, to.y - from.y);
        let len = (dx * dx + dy * dy).sqrt();
        (len > 1e-6 && len.is_finite()).then_some(Point::new(dx / len, dy / len))
    };
    let mut expanded = *quad;
    for index in 0..4 {
        let current = quad[index];
        let next = unit(current, quad[(index + 1) % 4])?;
        let previous = unit(current, quad[(index + 3) % 4])?;
        expanded[index] = Point::new(
            current.x - (next.x + previous.x) * distance,
            current.y - (next.y + previous.y) * distance,
        );
    }
    expanded
        .iter()
        .all(|point| point.x.is_finite() && point.y.is_finite())
        .then_some(expanded)
}

fn min_area_rect(points: &[(u32, u32)]) -> Option<Quad> {
    if points.len() < 3 {
        return None;
    }
    let mut hull: Vec<Point> = points
        .iter()
        .map(|&(x, y)| Point::new(x as f32, y as f32))
        .collect();
    hull.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    hull.dedup_by(|a, b| a.x == b.x && a.y == b.y);
    if hull.len() < 3 {
        return None;
    }
    let cross = |origin: Point, a: Point, b: Point| {
        (a.x - origin.x) * (b.y - origin.y) - (a.y - origin.y) * (b.x - origin.x)
    };
    let mut lower: Vec<Point> = Vec::new();
    for &point in &hull {
        while lower.len() >= 2
            && cross(lower[lower.len() - 2], lower[lower.len() - 1], point) <= 0.0
        {
            lower.pop();
        }
        lower.push(point);
    }
    let mut upper: Vec<Point> = Vec::new();
    for &point in hull.iter().rev() {
        while upper.len() >= 2
            && cross(upper[upper.len() - 2], upper[upper.len() - 1], point) <= 0.0
        {
            upper.pop();
        }
        upper.push(point);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    let hull = lower;
    if hull.len() < 3 {
        return None;
    }

    let mut best: Option<(f32, Quad)> = None;
    for index in 0..hull.len() {
        let start = hull[index];
        let end = hull[(index + 1) % hull.len()];
        let (dx, dy) = (end.x - start.x, end.y - start.y);
        let length = (dx * dx + dy * dy).sqrt();
        if length <= 1e-6 {
            continue;
        }
        let (ux, uy) = (dx / length, dy / length);
        let (vx, vy) = (-uy, ux);
        let (mut min_u, mut max_u) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
        for point in &hull {
            let u = point.x * ux + point.y * uy;
            let v = point.x * vx + point.y * vy;
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let area = (max_u - min_u) * (max_v - min_v);
        if best
            .as_ref()
            .is_some_and(|(best_area, _)| area >= *best_area)
        {
            continue;
        }
        let corner = |u: f32, v: f32| Point::new(u * ux + v * vx, u * uy + v * vy);
        let rectangle = order_quad([
            corner(min_u, min_v),
            corner(max_u, min_v),
            corner(max_u, max_v),
            corner(min_u, max_v),
        ]);
        best = Some((area, rectangle));
    }
    best.map(|(_, rectangle)| rectangle)
}

fn crop_quad(image: &RgbImage, quad: &Quad) -> Option<RgbImage> {
    let ordered = order_quad(*quad);
    let (raw_width, raw_height) = quad_dimensions(&ordered);
    if !raw_width.is_finite() || !raw_height.is_finite() {
        return None;
    }
    let width = raw_width.round().max(1.0) as u32;
    let height = raw_height.round().max(1.0) as u32;
    let coefficients = homography_to_quad(&ordered, width, height)?;
    let mut crop = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let (sx, sy) = project(&coefficients, f64::from(x), f64::from(y));
            crop.put_pixel(x, y, sample_bilinear(image, sx, sy));
        }
    }
    if f64::from(height) / f64::from(width) >= 1.5 {
        Some(image::imageops::rotate270(&crop))
    } else {
        Some(crop)
    }
}

fn project(coefficients: &[f64; 8], x: f64, y: f64) -> (f64, f64) {
    let denominator = coefficients[6] * x + coefficients[7] * y + 1.0;
    (
        (coefficients[0] * x + coefficients[1] * y + coefficients[2]) / denominator,
        (coefficients[3] * x + coefficients[4] * y + coefficients[5]) / denominator,
    )
}

fn homography_to_quad(quad: &Quad, width: u32, height: u32) -> Option<[f64; 8]> {
    let (width, height) = (f64::from(width), f64::from(height));
    let destinations = [
        (0.0, 0.0, quad[0]),
        (width, 0.0, quad[1]),
        (width, height, quad[2]),
        (0.0, height, quad[3]),
    ];
    let mut matrix = [[0.0_f64; 9]; 8];
    for (row, &(x, y, point)) in destinations.iter().enumerate() {
        let (u, v) = (f64::from(point.x), f64::from(point.y));
        matrix[row * 2] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u, u];
        matrix[row * 2 + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v, v];
    }
    for column in 0..8 {
        let (pivot_row, pivot_value) = (column..8)
            .map(|row| (row, matrix[row][column].abs()))
            .max_by(|left, right| left.1.total_cmp(&right.1))?;
        if pivot_value < 1e-12 {
            return None;
        }
        matrix.swap(column, pivot_row);
        for row in 0..8 {
            if row == column {
                continue;
            }
            let factor = matrix[row][column] / matrix[column][column];
            for entry in column..9 {
                matrix[row][entry] -= factor * matrix[column][entry];
            }
        }
    }
    let mut solution = [0.0_f64; 8];
    for (index, row) in matrix.iter().enumerate() {
        solution[index] = row[8] / row[index];
        if !solution[index].is_finite() {
            return None;
        }
    }
    Some(solution)
}

fn sample_bilinear(image: &RgbImage, x: f64, y: f64) -> Rgb<u8> {
    if !x.is_finite() || !y.is_finite() {
        return Rgb([0, 0, 0]);
    }
    let max_x = image.width().saturating_sub(1) as f64;
    let max_y = image.height().saturating_sub(1) as f64;
    let clamped_x = x.clamp(0.0, max_x);
    let clamped_y = y.clamp(0.0, max_y);
    let x0 = clamped_x.floor() as u32;
    let y0 = clamped_y.floor() as u32;
    let x1 = (x0 + 1).min(image.width().saturating_sub(1));
    let y1 = (y0 + 1).min(image.height().saturating_sub(1));
    let (fx, fy) = (
        (clamped_x - f64::from(x0)) as f32,
        (clamped_y - f64::from(y0)) as f32,
    );
    let pixels = [
        image.get_pixel(x0, y0),
        image.get_pixel(x1, y0),
        image.get_pixel(x0, y1),
        image.get_pixel(x1, y1),
    ];
    let mut channels = [0_u8; 3];
    for channel in 0..3 {
        let top = f32::from(pixels[0][channel]) * (1.0 - fx) + f32::from(pixels[1][channel]) * fx;
        let bottom =
            f32::from(pixels[2][channel]) * (1.0 - fx) + f32::from(pixels[3][channel]) * fx;
        channels[channel] = (top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8;
    }
    Rgb(channels)
}

fn polygon_score(probability: &[f32], width: usize, height: usize, quad: &Quad) -> f32 {
    let min_x = quad
        .iter()
        .map(|point| point.x)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .clamp(0.0, (width - 1) as f32) as usize;
    let max_x = quad
        .iter()
        .map(|point| point.x)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .clamp(0.0, (width - 1) as f32) as usize;
    let min_y = quad
        .iter()
        .map(|point| point.y)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .clamp(0.0, (height - 1) as f32) as usize;
    let max_y = quad
        .iter()
        .map(|point| point.y)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .clamp(0.0, (height - 1) as f32) as usize;
    if max_x <= min_x || max_y <= min_y {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            if contains_point(quad, x as f32, y as f32) {
                sum += f64::from(probability[y * width + x]);
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

fn det_postprocess(
    probability: &[f32],
    shape: &[i32],
    image_width: u32,
    image_height: u32,
    params: &DetParams,
) -> AppResult<Vec<Detection>> {
    let (map_height, map_width) = match shape {
        [1, 1, height, width] | [1, height, width] | [height, width] => (*height, *width),
        _ => {
            return Err(format!(
                "unsupported detection output shape {shape:?}: expected [1, 1, H, W], [1, H, W], or [H, W]"
            ));
        }
    };
    if map_height <= 0 || map_width <= 0 {
        return Err(format!(
            "detection output has non-positive dimensions: {map_height}x{map_width}"
        ));
    }
    let (map_width, map_height) = (map_width as usize, map_height as usize);
    let expected = map_width
        .checked_mul(map_height)
        .ok_or("detection map dimensions overflow")?;
    if probability.len() != expected {
        return Err(format!(
            "detection probability map has {} values, expected {expected} for shape {shape:?}",
            probability.len()
        ));
    }

    let mask: Vec<bool> = probability
        .iter()
        .map(|&value| value >= params.threshold)
        .collect();
    let mut visited = vec![false; expected];
    let mut stack = Vec::new();
    let mut points = Vec::new();
    let mut detections = Vec::new();
    let scale_x = image_width as f32 / map_width as f32;
    let scale_y = image_height as f32 / map_height as f32;

    for start in 0..expected {
        if !mask[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        points.clear();
        while let Some(index) = stack.pop() {
            let (x, y) = (index % map_width, index / map_width);
            points.push((x as u32, y as u32));
            for dy in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= map_width as i32 || ny >= map_height as i32 {
                        continue;
                    }
                    let neighbor = ny as usize * map_width + nx as usize;
                    if mask[neighbor] && !visited[neighbor] {
                        visited[neighbor] = true;
                        stack.push(neighbor);
                    }
                }
            }
        }
        if points.len() < 3 {
            continue;
        }
        let Some(rectangle) = min_area_rect(&points) else {
            continue;
        };
        let (rect_width, rect_height) = quad_dimensions(&rectangle);
        if rect_width.min(rect_height) < MIN_BOX_SIZE {
            continue;
        }
        if polygon_score(probability, map_width, map_height, &rectangle) < params.box_threshold {
            continue;
        }
        let Some(expanded) = unclip_quad(&rectangle, params.unclip_ratio) else {
            continue;
        };
        let (expanded_width, expanded_height) = quad_dimensions(&expanded);
        if expanded_width.min(expanded_height) < MIN_BOX_SIZE + 2.0 {
            continue;
        }
        let mut mapped = expanded;
        for point in &mut mapped {
            point.x = (point.x * scale_x).clamp(0.0, image_width as f32);
            point.y = (point.y * scale_y).clamp(0.0, image_height as f32);
        }
        detections.push(Detection {
            quad: order_quad(mapped),
        });
    }
    Ok(detections)
}

fn sort_detections(detections: &mut [Detection]) {
    detections.sort_by(|left, right| {
        let ((left_x, left_y), (right_x, right_y)) =
            (quad_origin(&left.quad), quad_origin(&right.quad));
        left_y.total_cmp(&right_y).then(left_x.total_cmp(&right_x))
    });
    for index in 1..detections.len() {
        let mut cursor = index;
        while cursor > 0 {
            let (previous_x, previous_y) = quad_origin(&detections[cursor - 1].quad);
            let (current_x, current_y) = quad_origin(&detections[cursor].quad);
            if (current_y - previous_y).abs() < 10.0 && current_x < previous_x {
                detections.swap(cursor - 1, cursor);
                cursor -= 1;
            } else {
                break;
            }
        }
    }
}

fn ctc_shape(shape: &[i32]) -> AppResult<(usize, usize)> {
    let (timesteps, classes) = match shape {
        [1, timesteps, classes] => (*timesteps, *classes),
        [timesteps, classes] => (*timesteps, *classes),
        _ => {
            return Err(format!(
                "unsupported recognition output shape {shape:?}: expected [1, T, C] or [T, C]"
            ));
        }
    };
    if timesteps < 0 || classes <= 0 {
        return Err(format!(
            "invalid recognition output shape: T={timesteps}, C={classes}"
        ));
    }
    Ok((timesteps as usize, classes as usize))
}

fn decode_ctc(data: &[f32], shape: &[i32], dict: &[String]) -> AppResult<(String, f32)> {
    let (timesteps, classes) = ctc_shape(shape)?;
    let expected = timesteps
        .checked_mul(classes)
        .ok_or("output element count overflows")?;
    if data.len() != expected {
        return Err(format!(
            "output data length {} does not match shape {shape:?} ({expected} elements)",
            data.len()
        ));
    }

    let mut text = String::new();
    let mut previous = None;
    let mut probability_sum = 0.0_f64;
    let mut emitted = 0_usize;
    for row in data.chunks_exact(classes) {
        let mut best_index = 0_usize;
        let mut best_value = f32::NEG_INFINITY;
        for (index, &value) in row.iter().enumerate() {
            if value > best_value {
                best_value = value;
                best_index = index;
            }
        }
        if best_index != 0 && Some(best_index) != previous {
            let mapped = if best_index - 1 < dict.len() {
                Some(dict[best_index - 1].as_str())
            } else if best_index == dict.len() + 1 {
                Some(" ")
            } else {
                None
            };
            if let Some(mapped) = mapped {
                text.push_str(mapped);
                probability_sum += f64::from(best_value.clamp(0.0, 1.0));
                emitted += 1;
            }
        }
        previous = Some(best_index);
    }
    let confidence = if emitted == 0 {
        0.0
    } else {
        (probability_sum / emitted as f64) as f32
    };
    Ok((text, confidence))
}

struct Detector {
    session: Session,
    input_name: String,
    output_name: String,
    limit: u32,
    params: DetParams,
}

impl Detector {
    fn open(path: &Path, args: &Args, config: &SessionConfig) -> AppResult<Self> {
        let interpreter = Interpreter::from_file(path).map_err(|error| {
            format!(
                "failed to load detection model '{}': {error}",
                path.display()
            )
        })?;
        let session = interpreter
            .create_session(config)
            .map_err(|error| format!("failed to create detection session: {error}"))?;
        let input_name = select_tensor_name(
            args.det_input.as_deref(),
            session.input_names(),
            "detection input",
            "--det-input",
        )?;
        let output_name = select_tensor_name(
            args.det_output.as_deref(),
            session.output_names(),
            "detection output",
            "--det-output",
        )?;
        Ok(Self {
            session,
            input_name,
            output_name,
            limit: args.det_limit,
            params: DetParams {
                threshold: args.det_thresh,
                box_threshold: args.det_box_thresh,
                unclip_ratio: args.det_unclip_ratio,
            },
        })
    }

    fn detect(&mut self, image: &RgbImage) -> AppResult<Vec<Detection>> {
        let Self {
            session,
            input_name,
            output_name,
            limit,
            params,
        } = self;
        let input = det_preprocess(image, *limit)?;
        prepare_input(session, input_name, &input.shape, "detection")?;
        let outputs = session
            .run(inputs![input_name.as_str() => input.data.as_slice()])
            .map_err(|error| format!("detection inference failed: {error}"))?;
        let (shape, probability) =
            outputs
                .try_extract_tensor::<f32>(output_name)
                .map_err(|error| {
                    format!("failed to extract detection output '{output_name}': {error}")
                })?;
        let mut detections = det_postprocess(
            probability,
            shape.dims(),
            image.width(),
            image.height(),
            params,
        )?;
        sort_detections(&mut detections);
        Ok(detections)
    }
}

struct Recognizer {
    session: Session,
    input_name: String,
    output_name: String,
    height: u32,
    dict: Vec<String>,
    warned_dict: bool,
}

impl Recognizer {
    fn open(args: &Args, config: &SessionConfig, dict: Vec<String>) -> AppResult<Self> {
        let interpreter = Interpreter::from_file(&args.rec_model).map_err(|error| {
            format!(
                "failed to load recognition model '{}': {error}",
                args.rec_model.display()
            )
        })?;
        let session = interpreter
            .create_session(config)
            .map_err(|error| format!("failed to create recognition session: {error}"))?;
        let input_name = select_tensor_name(
            args.rec_input.as_deref(),
            session.input_names(),
            "recognition input",
            "--rec-input",
        )?;
        let output_name = select_tensor_name(
            args.rec_output.as_deref(),
            session.output_names(),
            "recognition output",
            "--rec-output",
        )?;
        Ok(Self {
            session,
            input_name,
            output_name,
            height: args.rec_height,
            dict,
            warned_dict: false,
        })
    }

    fn recognize(&mut self, image: &RgbImage, max_width: u32) -> AppResult<Recognition> {
        let Self {
            session,
            input_name,
            output_name,
            height,
            dict,
            warned_dict,
        } = self;
        let input = rec_preprocess(image, *height, max_width)?;
        prepare_input(session, input_name, &input.shape, "recognition")?;
        let outputs = session
            .run(inputs![input_name.as_str() => input.data.as_slice()])
            .map_err(|error| format!("recognition inference failed: {error}"))?;
        let (shape, values) = outputs
            .try_extract_tensor::<f32>(output_name)
            .map_err(|error| {
                format!("failed to extract recognition output '{output_name}': {error}")
            })?;
        if !*warned_dict {
            *warned_dict = true;
            let classes = ctc_shape(shape.dims())?.1;
            if classes != dict.len() + 1 && classes != dict.len() + 2 {
                eprintln!(
                    "warning: recognition model has {classes} output classes but dictionary has {} \
                     entries (expected {} or {}); use the dictionary that matches the model",
                    dict.len(),
                    dict.len() + 1,
                    dict.len() + 2
                );
            }
        }
        let (text, confidence) = decode_ctc(values, shape.dims(), dict)?;
        Ok(Recognition { text, confidence })
    }
}

fn prepare_input(
    session: &mut Session,
    input_name: &str,
    shape: &[i32; 4],
    stage: &str,
) -> AppResult<()> {
    session.resize_input(input_name, shape).map_err(|error| {
        format!("failed to resize {stage} input '{input_name}' to {shape:?}: {error}")
    })?;
    let info = session.input_info(input_name).map_err(|error| {
        format!("failed to query {stage} input '{input_name}' metadata: {error}")
    })?;
    if info.dtype() != DType::Float32
        || info.layout() != DimensionType::Nchw
        || info.shape().dims() != shape
    {
        return Err(format!(
            "{stage} input '{input_name}' expects Float32 Nchw {shape:?}, got {:?} {:?} {:?}",
            info.dtype(),
            info.layout(),
            info.shape().dims()
        ));
    }
    Ok(())
}

fn recognize_regions(
    recognizer: &mut Recognizer,
    detections: &[Detection],
    image: &RgbImage,
    max_width: u32,
) -> AppResult<Vec<RecognizedRegion>> {
    let mut results = Vec::new();
    for detection in detections {
        let crop =
            crop_quad(image, &detection.quad).ok_or("failed to crop a detected text region")?;
        let recognition = recognizer.recognize(&crop, max_width)?;
        if recognition.text.is_empty() {
            continue;
        }
        results.push(RecognizedRegion {
            quad: detection.quad,
            text: recognition.text,
            confidence: recognition.confidence,
        });
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(arguments: &[&str]) -> Result<Args, clap::Error> {
        Args::try_parse_from(arguments)
    }

    #[test]
    fn args_parse_and_validate() {
        let rec_only = parse(&[
            "ppocr",
            "in.png",
            "--rec-model",
            "rec.mnn",
            "--dict",
            "keys.txt",
        ])
        .expect("rec-only args");
        assert!(rec_only.det_model.is_none());
        rec_only.validate().expect("valid rec-only args");

        let full = parse(&[
            "ppocr",
            "page.jpg",
            "--det-model",
            "det.mnn",
            "--rec-model",
            "rec.mnn",
            "--dict",
            "keys.txt",
            "--det-limit",
            "1280",
            "--rec-height",
            "32",
        ])
        .expect("pipeline args");
        assert_eq!(full.det_limit, 1280);
        assert_eq!(full.rec_height, 32);
        full.validate().expect("valid pipeline args");

        let mut invalid = full;
        invalid.det_thresh = 1.5;
        assert!(invalid.validate().is_err());
        assert!(parse(&["ppocr", "in.png", "--rec-model", "rec.mnn"]).is_err());
    }

    #[test]
    fn detection_geometry_and_postprocess() {
        assert_eq!(
            det_resize_dimensions(1200, 168, 960).expect("dims"),
            (960, 128)
        );

        let (width, height) = (64_usize, 64_usize);
        let mut probability = vec![0.0_f32; width * height];
        for y in 20..31 {
            for x in 10..30 {
                probability[y * width + x] = 1.0;
            }
        }
        let params = DetParams {
            threshold: 0.3,
            box_threshold: 0.5,
            unclip_ratio: 0.0,
        };
        let detections =
            det_postprocess(&probability, &[1, 1, 64, 64], 640, 640, &params).expect("detect");
        assert_eq!(detections.len(), 1);
        let (box_width, box_height) = quad_dimensions(&detections[0].quad);
        assert!((box_width - 190.0).abs() < 20.0, "{box_width}");
        assert!((box_height - 100.0).abs() < 20.0, "{box_height}");
    }

    #[test]
    fn crop_rectifies_and_rotates_tall_regions() {
        let mut image = RgbImage::new(20, 10);
        for y in 0..10 {
            for x in 0..20 {
                image.put_pixel(x, y, Rgb([x as u8, y as u8, 7]));
            }
        }
        let quad = [
            Point::new(2.0, 1.0),
            Point::new(12.0, 1.0),
            Point::new(12.0, 5.0),
            Point::new(2.0, 5.0),
        ];
        let crop = crop_quad(&image, &quad).expect("crop");
        assert_eq!(crop.dimensions(), (10, 4));
        assert_eq!(crop.get_pixel(0, 0), &Rgb([2, 1, 7]));

        let tall = [
            Point::new(1.0, 0.0),
            Point::new(5.0, 0.0),
            Point::new(5.0, 8.0),
            Point::new(1.0, 8.0),
        ];
        let rotated = crop_quad(&image, &tall).expect("tall crop");
        assert_eq!(rotated.dimensions(), (8, 4));
        assert_eq!(rotated.get_pixel(0, 3), &Rgb([1, 0, 7]));
    }

    #[test]
    fn preprocessing_encodes_bgr_nchw() {
        let image = RgbImage::from_pixel(32, 32, Rgb([255, 128, 0]));
        let input = det_preprocess(&image, 960).expect("det preprocess");
        assert_eq!(input.shape, [1, 3, 32, 32]);
        let plane = 32 * 32;
        let expected = [
            (0.0 - DET_MEAN_BGR[0]) / DET_STD_BGR[0],
            (128.0 / 255.0 - DET_MEAN_BGR[1]) / DET_STD_BGR[1],
            (1.0 - DET_MEAN_BGR[2]) / DET_STD_BGR[2],
        ];
        for (channel, value) in expected.into_iter().enumerate() {
            assert!((input.data[channel * plane] - value).abs() < 1e-5);
        }

        let mut line = RgbImage::new(2, 1);
        line.put_pixel(0, 0, Rgb([255, 0, 0]));
        line.put_pixel(1, 0, Rgb([0, 255, 0]));
        let input = rec_preprocess(&line, 1, 0).expect("rec preprocess");
        assert_eq!(input.shape, [1, 3, 1, 2]);
        assert!((input.data[0] + 1.0).abs() < 1e-6);
        assert!((input.data[4] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn ctc_decode_collapses_blanks_and_maps_space_class() {
        let dict = vec!["a".to_owned(), "b".to_owned()];
        let rows = [
            [0.1_f32, 0.9, 0.0, 0.0],
            [0.1, 0.8, 0.0, 0.1],
            [1.0, 0.0, 0.0, 0.0],
            [0.2, 0.7, 0.1, 0.0],
            [0.1, 0.0, 0.1, 0.6],
            [0.1, 0.0, 0.5, 0.2],
        ];
        let data: Vec<f32> = rows.iter().flatten().copied().collect();
        let (text, confidence) = decode_ctc(&data, &[6, 4], &dict).expect("decode");
        assert_eq!(text, "aa b");
        assert!((confidence - 0.675).abs() < 1e-5);
        assert!(decode_ctc(&data, &[2, 6, 4], &dict).is_err());
    }
}
