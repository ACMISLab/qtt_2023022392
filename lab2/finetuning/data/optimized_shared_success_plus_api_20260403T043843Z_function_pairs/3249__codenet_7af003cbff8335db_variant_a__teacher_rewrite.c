/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3249
 * Dataset record id: teacher::codenet_7af003cbff8335db_variant_a::grounded_direct_v1
 * sample_id: codenet_7af003cbff8335db_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int contains_point(const double *coords, int n, double px, double py) {
    int in = 0;
    for (int i = 0; i < n; ++i) {
        int j = i + 1;
        if (j == n) {
            j = 0;
        }
        double ax = coords[2 * i] - px;
        double ay = coords[2 * i + 1] - py;
        double bx = coords[2 * j] - px;
        double by = coords[2 * j + 1] - py;
        if (ay > by) {
            double tx = ax;
            double ty = ay;
            ax = bx;
            ay = by;
            bx = tx;
            by = ty;
        }
        double cross = ax * by - ay * bx;
        double dot = ax * bx + ay * by;
        if (cross == 0.0 && dot <= 0.0) {
            return 2;
        }
        if (ay <= 0.0 && 0.0 < by && cross < 0.0) {
            in = 1 - in;
        }
    }
    return in;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int contains_point(const double *coords, int n, double px, double py)
{
    int in = 0;
    const ptrdiff_t stride_bytes = (ptrdiff_t)(2 * (int)sizeof(double));

    int i = 0;
    while (i + 1 < n) {
        int remaining = (n - 1) - i;
        size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);

        const double *a_ptr = coords + (ptrdiff_t)(2 * i);
        const double *b_ptr = a_ptr + 2;

        vfloat64m1_t ax = __riscv_vfsub_vf_f64m1(__riscv_vlse64_v_f64m1(a_ptr + 0, stride_bytes, vl), px, vl);
        vfloat64m1_t ay = __riscv_vfsub_vf_f64m1(__riscv_vlse64_v_f64m1(a_ptr + 1, stride_bytes, vl), py, vl);
        vfloat64m1_t bx = __riscv_vfsub_vf_f64m1(__riscv_vlse64_v_f64m1(b_ptr + 0, stride_bytes, vl), px, vl);
        vfloat64m1_t by = __riscv_vfsub_vf_f64m1(__riscv_vlse64_v_f64m1(b_ptr + 1, stride_bytes, vl), py, vl);

        vbool64_t m_swap = __riscv_vmfgt_vv_f64m1_b64(ay, by, vl);

        vfloat64m1_t ax0 = ax;
        vfloat64m1_t ay0 = ay;
        vfloat64m1_t bx0 = bx;
        vfloat64m1_t by0 = by;
        ax = __riscv_vmerge_vvm_f64m1(ax0, bx0, m_swap, vl);
        ay = __riscv_vmerge_vvm_f64m1(ay0, by0, m_swap, vl);
        bx = __riscv_vmerge_vvm_f64m1(bx0, ax0, m_swap, vl);
        by = __riscv_vmerge_vvm_f64m1(by0, ay0, m_swap, vl);

        vfloat64m1_t cross =
            __riscv_vfsub_vv_f64m1(__riscv_vfmul_vv_f64m1(ax, by, vl), __riscv_vfmul_vv_f64m1(ay, bx, vl), vl);
        vfloat64m1_t dot =
            __riscv_vfadd_vv_f64m1(__riscv_vfmul_vv_f64m1(ax, bx, vl), __riscv_vfmul_vv_f64m1(ay, by, vl), vl);

        vbool64_t m_on_edge =
            __riscv_vmand_mm_b64(__riscv_vmfeq_vf_f64m1_b64(cross, 0.0, vl), __riscv_vmfle_vf_f64m1_b64(dot, 0.0, vl), vl);
        if (__riscv_vcpop_m_b64(m_on_edge, vl) != 0) {
            return 2;
        }

        vbool64_t m_crossing =
            __riscv_vmand_mm_b64(
                __riscv_vmand_mm_b64(__riscv_vmfle_vf_f64m1_b64(ay, 0.0, vl),
                                     __riscv_vmfgt_vf_f64m1_b64(by, 0.0, vl), vl),
                __riscv_vmflt_vf_f64m1_b64(cross, 0.0, vl), vl);
        in ^= (int)(__riscv_vcpop_m_b64(m_crossing, vl) & 1UL);

        i += (int)vl;
    }

    for (; i < n; ++i) {
        int j = i + 1;
        if (j == n) {
            j = 0;
        }
        double ax = coords[2 * i] - px;
        double ay = coords[2 * i + 1] - py;
        double bx = coords[2 * j] - px;
        double by = coords[2 * j + 1] - py;
        if (ay > by) {
            double tx = ax;
            double ty = ay;
            ax = bx;
            ay = by;
            bx = tx;
            by = ty;
        }
        double cross = ax * by - ay * bx;
        double dot = ax * bx + ay * by;
        if (cross == 0.0 && dot <= 0.0) {
            return 2;
        }
        if (ay <= 0.0 && 0.0 < by && cross < 0.0) {
            in = 1 - in;
        }
    }

    return in;
}
