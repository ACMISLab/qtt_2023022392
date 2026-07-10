/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4535
 * Dataset record id: teacher::codenet_af0e188a2e54a488_variant_b::grounded_direct_v1
 * sample_id: codenet_af0e188a2e54a488_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int block_neighborhood_gcd(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    if (!src || !dst || rows < 2 || cols < 2 || src_stride < cols || dst_stride < (cols - 1)) {
        return 0;
    }

    int produced = 0;
    int r = 0;
    while (r < rows - 1) {
        const int *row0 = src + r * src_stride;
        const int *row1 = row0 + src_stride;
        int *out = dst + r * dst_stride;

        int c = 0;
        while (c < cols - 1) {
            int a = row0[c];
            int b = row0[c + 1];
            int d = row1[c];
            int e = row1[c + 1];

            if (a < 0) a = -a;
            if (b < 0) b = -b;
            if (d < 0) d = -d;
            if (e < 0) e = -e;

            int x = a + e;
            int y = b + d;

            if (x == 0) {
                out[c] = y;
            } else if (y == 0) {
                out[c] = x;
            } else {
                while (y != 0) {
                    int rem = x % y;
                    x = y;
                    y = rem;
                }
                out[c] = x;
            }

            produced += 1;
            c += 1;
        }
        r += 1;
    }

    return produced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_gcd(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (!src || !dst || rows < 2 || cols < 2 || src_stride < cols || dst_stride < (cols - 1)) {
        return 0;
    }

    int produced = 0;
    const int limit = cols - 1;
    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = src + r * src_stride;
        const int *row1 = row0 + src_stride;
        int *out = dst + r * dst_stride;

        for (int c = 0; c < limit; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));

            vint32m1_t va = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
            vint32m1_t vd = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t ve = __riscv_vle32_v_i32m1(row1 + c + 1, vl);

            vbool32_t ma = __riscv_vmslt_vx_i32m1_b32(va, 0, vl);
            vbool32_t mb = __riscv_vmslt_vx_i32m1_b32(vb, 0, vl);
            vbool32_t md = __riscv_vmslt_vx_i32m1_b32(vd, 0, vl);
            vbool32_t me = __riscv_vmslt_vx_i32m1_b32(ve, 0, vl);

            va = __riscv_vmerge_vvm_i32m1(va, __riscv_vneg_v_i32m1(va, vl), ma, vl);
            vb = __riscv_vmerge_vvm_i32m1(vb, __riscv_vneg_v_i32m1(vb, vl), mb, vl);
            vd = __riscv_vmerge_vvm_i32m1(vd, __riscv_vneg_v_i32m1(vd, vl), md, vl);
            ve = __riscv_vmerge_vvm_i32m1(ve, __riscv_vneg_v_i32m1(ve, vl), me, vl);

            vint32m1_t x = __riscv_vadd_vv_i32m1(va, ve, vl);
            vint32m1_t y = __riscv_vadd_vv_i32m1(vb, vd, vl);

            vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
            while (__riscv_vcpop_m_b32(m_active, vl) != 0) {
                vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(y, 0, vl);
                vint32m1_t y_safe = __riscv_vmerge_vvm_i32m1(y, __riscv_vmv_v_x_i32m1(1, vl), m_zero, vl);

                vint32m1_t rem = __riscv_vrem_vv_i32m1(x, y_safe, vl);
                vint32m1_t x_new = y;
                x = __riscv_vmerge_vvm_i32m1(x, x_new, m_active, vl);
                y = __riscv_vmerge_vvm_i32m1(y, rem, m_active, vl);

                m_active = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
            }

            __riscv_vse32_v_i32m1(out + c, x, vl);
            produced += (int)vl;
            c += (int)vl;
        }
    }

    return produced;
}
