/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6052
 * Dataset record id: teacher::codenet_43383f73c9dad0e9_variant_b::whitelist_strict_v1
 * sample_id: codenet_43383f73c9dad0e9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long fenwick2d_window_sum(const long long *tree, int rows, int cols, int top, int left, int bottom, int right) {
    if (tree == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (top > bottom) {
        int t = top;
        top = bottom;
        bottom = t;
    }
    if (left > right) {
        int t = left;
        left = right;
        right = t;
    }

    if (top < 0) top = 0;
    if (left < 0) left = 0;
    if (bottom >= rows) bottom = rows - 1;
    if (right >= cols) right = cols - 1;

    if (top > bottom || left > right) {
        return 0;
    }

    int qr[4];
    int qc[4];
    int sgn[4];

    qr[0] = bottom + 1; qc[0] = right + 1; sgn[0] = 1;
    qr[1] = top;        qc[1] = right + 1; sgn[1] = -1;
    qr[2] = bottom + 1; qc[2] = left;      sgn[2] = -1;
    qr[3] = top;        qc[3] = left;      sgn[3] = 1;

    long long total = 0;
    int k = 0;
    while (k < 4) {
        long long partial = 0;
        int i = qr[k];
        while (i > 0) {
            int j = qc[k];
            while (j > 0) {
                long long idx = (long long)i * (cols + 1) + j;
                partial += tree[idx];
                j -= (j & -j);
            }
            i -= (i & -i);
        }
        total += sgn[k] * partial;
        k++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long fenwick2d_window_sum(const long long *tree, int rows, int cols, int top, int left, int bottom, int right)
{
    if (tree == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (top > bottom) {
        int t = top;
        top = bottom;
        bottom = t;
    }
    if (left > right) {
        int t = left;
        left = right;
        right = t;
    }

    if (top < 0) top = 0;
    if (left < 0) left = 0;
    if (bottom >= rows) bottom = rows - 1;
    if (right >= cols) right = cols - 1;

    if (top > bottom || left > right) {
        return 0;
    }

    int qr[4];
    int qc[4];
    int sgn[4];

    qr[0] = bottom + 1; qc[0] = right + 1; sgn[0] = 1;
    qr[1] = top;        qc[1] = right + 1; sgn[1] = -1;
    qr[2] = bottom + 1; qc[2] = left;      sgn[2] = -1;
    qr[3] = top;        qc[3] = left;      sgn[3] = 1;

    const uint64_t stride64 = (uint64_t)((long long)cols + 1LL);

    uint64_t qi_arr[4];
    uint64_t qj_arr[4];
    int64_t sgn_arr[4];
    qi_arr[0] = (uint64_t)qr[0];
    qi_arr[1] = (uint64_t)qr[1];
    qi_arr[2] = (uint64_t)qr[2];
    qi_arr[3] = (uint64_t)qr[3];
    qj_arr[0] = (uint64_t)qc[0];
    qj_arr[1] = (uint64_t)qc[1];
    qj_arr[2] = (uint64_t)qc[2];
    qj_arr[3] = (uint64_t)qc[3];
    sgn_arr[0] = (int64_t)sgn[0];
    sgn_arr[1] = (int64_t)sgn[1];
    sgn_arr[2] = (int64_t)sgn[2];
    sgn_arr[3] = (int64_t)sgn[3];

    size_t vl = __riscv_vsetvl_e64m2(4);
    vuint64m2_t vi = __riscv_vle64_v_u64m2(qi_arr, vl);
    vuint64m2_t vj_init = __riscv_vle64_v_u64m2(qj_arr, vl);
    vint64m2_t vsgn = __riscv_vle64_v_i64m2(sgn_arr, vl);

    const vuint64m2_t vzero_u64 = __riscv_vmv_v_x_u64m2(0, vl);
    const vint64m2_t vzero_i64 = __riscv_vmv_v_x_i64m2(0, vl);
    const int64_t *tree64 = (const int64_t *)(const void *)tree;

    vint64m2_t vpartial = vzero_i64;

    for (int it_i = 0; it_i < 32; ++it_i) {
        vbool32_t m_i = __riscv_vmsne_vx_u64m2_b32(vi, 0, vl);
        vuint64m2_t vj = __riscv_vmerge_vvm_u64m2(vzero_u64, vj_init, m_i, vl);

        for (int it_j = 0; it_j < 32; ++it_j) {
            vbool32_t m_j = __riscv_vmsne_vx_u64m2_b32(vj, 0, vl);
            vbool32_t m_active = __riscv_vmand_mm_b32(m_i, m_j, vl);

            vuint64m2_t idx = __riscv_vadd_vv_u64m2(__riscv_vmul_vx_u64m2(vi, stride64, vl), vj, vl);
            vuint64m2_t off = __riscv_vmul_vx_u64m2(idx, (uint64_t)sizeof(long long), vl);
            off = __riscv_vmerge_vvm_u64m2(vzero_u64, off, m_active, vl);

            vint64m2_t vval = __riscv_vloxei64_v_i64m2(tree64, off, vl);
            vval = __riscv_vmerge_vvm_i64m2(vzero_i64, vval, m_active, vl);
            vpartial = __riscv_vadd_vv_i64m2(vpartial, vval, vl);

            vuint64m2_t vnegj = __riscv_vsub_vv_u64m2(vzero_u64, vj, vl);
            vuint64m2_t lowj = __riscv_vand_vv_u64m2(vj, vnegj, vl);
            vj = __riscv_vsub_vv_u64m2(vj, lowj, vl);
        }

        vuint64m2_t vnegi = __riscv_vsub_vv_u64m2(vzero_u64, vi, vl);
        vuint64m2_t lowi = __riscv_vand_vv_u64m2(vi, vnegi, vl);
        vi = __riscv_vsub_vv_u64m2(vi, lowi, vl);
    }

    vint64m2_t vsigned = __riscv_vmul_vv_i64m2(vpartial, vsgn, vl);
    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vsigned, v0, vl);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
}
