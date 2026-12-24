using CairoMakie

const CSS_PX_PER_INCH = 96.0
const PT_PER_INCH = 72.0
const MM_PER_INCH = 25.4
mm_to_px(mm::Real) = Float64(mm) * CSS_PX_PER_INCH / MM_PER_INCH
pt_to_px(pt::Real) = Float64(pt) * CSS_PX_PER_INCH / PT_PER_INCH

const JGCD_COLORS = ("#2E8CD1", "#EB852E", "#009E73", "#D62728")
const MC_SAMPLE_COLOR = "#CCCCCC"

"""
    jgcd_theme(; base_pt=9.5, line_pt=1.35, font="Times New Roman")

Makie theme for journal figures. Text sizes are in pt and line widths in pt,
converted to Makie's CSS pixel units. It does not change the global theme;
use it with `with_theme`.
"""
function jgcd_theme(; base_pt::Real=9.5, line_pt::Real=1.35, font="Times New Roman")
    bold = font == "Times New Roman" ? "Times New Roman Bold" : font
    tick, label = pt_to_px(0.95base_pt), pt_to_px(base_pt)
    grid = (; xgridcolor=(:gray, 0.18), ygridcolor=(:gray, 0.18), xgridwidth=0.5, ygridwidth=0.5)
    return Theme(;
        fontsize=label,
        fonts=(; regular=font, bold),
        linewidth=pt_to_px(line_pt), backgroundcolor=:white,
        palette=(; color=collect(JGCD_COLORS)),
        Axis=(; xticklabelsize=tick, yticklabelsize=tick, xlabelsize=label, ylabelsize=label,
            titlesize=label, titlefont=:regular, titlealign=:left,
            xlabelpadding=2.5, ylabelpadding=2.5,
            xgridvisible=true, ygridvisible=true, xminorgridvisible=false, yminorgridvisible=false,
            spinewidth=1.0, xtickalign=1, ytickalign=1, grid...),
        Axis3=(; xticklabelsize=tick, yticklabelsize=tick, zticklabelsize=tick,
            xlabelsize=label, ylabelsize=label, zlabelsize=label, titlesize=label,
            xgridvisible=true, ygridvisible=true, zgridvisible=true,
            xtickalign=1, ytickalign=1, ztickalign=1,
            zgridcolor=(:gray, 0.18), zgridwidth=0.5, grid...),
        Legend=(; labelsize=tick, titlesize=label, framevisible=true, framewidth=pt_to_px(0.45),
            padding=(4, 4, 2, 2), patchsize=(18, 8), colgap=12, rowgap=2, patchlabelgap=4),
        Label=(; fontsize=label))
end

"""
    paper_figure(; width_mm=160, height_mm=100, padding_mm=1.5, theme=jgcd_theme())

Figure of the given physical size (160 mm is a double-column width). Axes and
plots created inside `with_theme(theme)` take the journal style.
"""
function paper_figure(; width_mm::Real=160, height_mm::Real=100, padding_mm::Real=1.5,
        theme=jgcd_theme())
    return with_theme(theme) do
        Figure(; size=(mm_to_px(width_mm), mm_to_px(height_mm)), figure_padding=mm_to_px(padding_mm))
    end
end

"""
    save_figure(stem, fig; formats=("pdf", "png"), dpi=300)

Save `fig` as `stem.<format>` for each format at its physical size: vector
output at 0.75 pt per unit, PNG at `dpi`. Returns the paths.
"""
function save_figure(stem::AbstractString, fig; formats=("pdf", "png"), dpi::Real=300)
    paths = String[]
    for ext in formats
        path = stem * "." * ext
        if ext == "png"
            save(path, fig; px_per_unit=dpi / CSS_PX_PER_INCH)
        else
            save(path, fig; pt_per_unit=PT_PER_INCH / CSS_PX_PER_INCH)
        end
        push!(paths, path)
    end
    return paths
end
