/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3431
 * Dataset record id: teacher::codenet_823717a2294588fa_variant_a::grounded_direct_v1
 * sample_id: codenet_823717a2294588fa_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
double accumulate_reference_fan(const double *xy, int vertex_count, int stride, double px, double py, double gate) {
    double sum = 0.0;
    double adjustment = 0.0;

    if (xy == 0 || vertex_count < 3 || stride < 2) {
        return 0.0;
    }

    for (int i = 0; i < vertex_count; ++i) {
        int j = i + 1;
        if (j == vertex_count) {
            j = 0;
        }

        int bi = i * stride;
        int bj = j * stride;

        double ax = xy[bi] - px;
        double ay = xy[bi + 1] - py;
        double bx = xy[bj] - px;
        double by = xy[bj + 1] - py;

        double cross = ax * by - bx * ay;
        if (cross < 0.0) {
            cross = -cross;
        }
        sum += 0.5 * cross;

        double edge_dx = xy[bj] - xy[bi];
        double edge_dy = xy[bj + 1] - xy[bi + 1];
        double edge_len2 = edge_dx * edge_dx + edge_dy * edge_dy;

        if (edge_len2 > gate) {
            adjustment += 0.25 * edge_len2;
        } else {
            adjustment -= 0.1 * (gate - edge_len2);
        }
    }

    return sum + adjustment;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double accumulate_reference_fan(const double *xy, int vertex_count, int stride, double px, double py, double gate)
{
    if (xy == 0 || vertex_count < 3 || stride < 2) {
        return 0.0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
    const int main_count = vertex_count - 1;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)main_count);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    const double gate_pt1 = 0.1 * gate;
    for (int i = 0; i < main_count; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(main_count - i));

        const double *base_i = xy + (ptrdiff_t)i * (ptrdiff_t)stride;
        const double *base_j = base_i + stride;

        vfloat64m1_t xi = __riscv_vlse64_v_f64m1(base_i, byte_stride, vl);
        vfloat64m1_t yi = __riscv_vlse64_v_f64m1(base_i + 1, byte_stride, vl);
        vfloat64m1_t xj = __riscv_vlse64_v_f64m1(base_j, byte_stride, vl);
        vfloat64m1_t yj = __riscv_vlse64_v_f64m1(base_j + 1, byte_stride, vl);

        vfloat64m1_t ax = __riscv_vfsub_vf_f64m1(xi, px, vl);
        vfloat64m1_t ay = __riscv_vfsub_vf_f64m1(yi, py, vl);
        vfloat64m1_t bx = __riscv_vfsub_vf_f64m1(xj, px, vl);
        vfloat64m1_t by = __riscv_vfsub_vf_f64m1(yj, py, vl);

        vfloat64m1_t cross = __riscv_vfsub_vv_f64m1(__riscv_vfmul_vv_f64m1(ax, by, vl),
                                                   __riscv_vfmul_vv_f64m1(bx, ay, vl), vl);
        vfloat64m1_t area_term = __riscv_vfmul_vf_f64m1(__riscv_vfabs_v_f64m1(cross, vl), 0.5, vl);

        vfloat64m1_t edge_dx = __riscv_vfsub_vv_f64m1(xj, xi, vl);
        vfloat64m1_t edge_dy = __riscv_vfsub_vv_f64m1(yj, yi, vl);
        vfloat64m1_t edge_len2 =
            __riscv_vfadd_vv_f64m1(__riscv_vfmul_vv_f64m1(edge_dx, edge_dx, vl),
                                  __riscv_vfmul_vv_f64m1(edge_dy, edge_dy, vl), vl);

        vfloat64m1_t adj = __riscv_vfsub_vf_f64m1(__riscv_vfmul_vf_f64m1(edge_len2, 0.1, vl), gate_pt1, vl);
        vfloat64m1_t adj_then = __riscv_vfmul_vf_f64m1(edge_len2, 0.25, vl);
        vbool64_t m_then = __riscv_vmfgt_vf_f64m1_b64(edge_len2, gate, vl);
        adj = __riscv_vmerge_vvm_f64m1(adj, adj_then, m_then, vl);

        vfloat64m1_t vcontrib = __riscv_vfadd_vv_f64m1(area_term, adj, vl);
        vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, vcontrib, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    double total = __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax));

    {
        int bi = (vertex_count - 1) * stride;
        int bj = 0;

        double ax = xy[bi] - px;
        double ay = xy[bi + 1] - py;
        double bx = xy[bj] - px;
        double by = xy[bj + 1] - py;

        double cross = ax * by - bx * ay;
        if (cross < 0.0) {
            cross = -cross;
        }
        total += 0.5 * cross;

        double edge_dx = xy[bj] - xy[bi];
        double edge_dy = xy[bj + 1] - xy[bi + 1];
        double edge_len2 = edge_dx * edge_dx + edge_dy * edge_dy;

        if (edge_len2 > gate) {
            total += 0.25 * edge_len2;
        } else {
            total -= 0.1 * (gate - edge_len2);
        }
    }

    return total;
}
