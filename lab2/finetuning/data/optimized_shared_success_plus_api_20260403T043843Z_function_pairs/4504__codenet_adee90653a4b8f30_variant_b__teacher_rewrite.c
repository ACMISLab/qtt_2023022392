/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4504
 * Dataset record id: teacher::codenet_adee90653a4b8f30_variant_b::grounded_direct_v1
 * sample_id: codenet_adee90653a4b8f30_variant_b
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
long long neighborhood_product_score(const int *matrix, int rows, int cols, int stride)
{
    long long product = 1;
    int i, j, di, dj;
    long long step = 1;

    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (i = 1; i < rows - 1; ++i) {
        for (j = 1; j < cols - 1; ++j) {
            long long neighborhood_sum = 0;
            for (di = -1; di <= 1; ++di) {
                const int *row_ptr = matrix + (i + di) * stride;
                for (dj = -1; dj <= 1; ++dj) {
                    neighborhood_sum += (long long)row_ptr[j + dj];
                }
            }

            if (neighborhood_sum < 0) {
                neighborhood_sum = -neighborhood_sum;
            }

            product *= ((neighborhood_sum + step) % 13) + 1;
            ++step;
        }
    }

    return product;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long neighborhood_product_score(const int *matrix, int rows, int cols, int stride)
{
    long long step = 1;

    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    const int interior_cols = cols - 2;
    const size_t vl = __riscv_vsetvl_e64m2((size_t)interior_cols);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
    const vint64m2_t vone64 = __riscv_vmv_v_x_i64m2(1, vl);
    const vuint64m2_t vid = __riscv_vid_v_u64m2(vl);

    vint64m2_t vprod = vone64;

    for (int i = 1; i < rows - 1; ++i) {
        const int *row_m1 = matrix + (i - 1) * stride;
        const int *row_0 = matrix + i * stride;
        const int *row_p1 = matrix + (i + 1) * stride;

        int j = 1;
        const int interior_end = cols - 1;
        while (j < interior_end) {
            const int remaining = interior_end - j;
            const int chunk = (remaining < (int)vl) ? remaining : (int)vl;

            const vbool32_t m = __riscv_vmsltu_vx_u64m2_b32(vid, (unsigned long long)chunk, vl);
            const vbool32_t m_tail = __riscv_vmnot_m_b32(m, vl);

            vint32m1_t a_m1 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_m1 + (j - 1)), vl);
            vint32m1_t b_m1 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_m1 + j), vl);
            vint32m1_t c_m1 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_m1 + (j + 1)), vl);
            a_m1 = __riscv_vmerge_vxm_i32m1(a_m1, 0, m_tail, vl);
            b_m1 = __riscv_vmerge_vxm_i32m1(b_m1, 0, m_tail, vl);
            c_m1 = __riscv_vmerge_vxm_i32m1(c_m1, 0, m_tail, vl);
            vint64m2_t sum_m1 = __riscv_vwadd_vv_i64m2(a_m1, b_m1, vl);
            sum_m1 = __riscv_vwadd_wv_i64m2(sum_m1, c_m1, vl);

            vint32m1_t a_0 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_0 + (j - 1)), vl);
            vint32m1_t b_0 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_0 + j), vl);
            vint32m1_t c_0 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_0 + (j + 1)), vl);
            a_0 = __riscv_vmerge_vxm_i32m1(a_0, 0, m_tail, vl);
            b_0 = __riscv_vmerge_vxm_i32m1(b_0, 0, m_tail, vl);
            c_0 = __riscv_vmerge_vxm_i32m1(c_0, 0, m_tail, vl);
            vint64m2_t sum_0 = __riscv_vwadd_vv_i64m2(a_0, b_0, vl);
            sum_0 = __riscv_vwadd_wv_i64m2(sum_0, c_0, vl);

            vint32m1_t a_p1 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_p1 + (j - 1)), vl);
            vint32m1_t b_p1 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_p1 + j), vl);
            vint32m1_t c_p1 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_p1 + (j + 1)), vl);
            a_p1 = __riscv_vmerge_vxm_i32m1(a_p1, 0, m_tail, vl);
            b_p1 = __riscv_vmerge_vxm_i32m1(b_p1, 0, m_tail, vl);
            c_p1 = __riscv_vmerge_vxm_i32m1(c_p1, 0, m_tail, vl);
            vint64m2_t sum_p1 = __riscv_vwadd_vv_i64m2(a_p1, b_p1, vl);
            sum_p1 = __riscv_vwadd_wv_i64m2(sum_p1, c_p1, vl);

            vint64m2_t vneigh = __riscv_vadd_vv_i64m2(sum_m1, sum_0, vl);
            vneigh = __riscv_vadd_vv_i64m2(vneigh, sum_p1, vl);

            const vbool32_t neg = __riscv_vmslt_vx_i64m2_b32(vneigh, 0, vl);
            const vint64m2_t vneg = __riscv_vneg_v_i64m2(vneigh, vl);
            const vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(vneigh, vneg, neg, vl);

            const vuint64m2_t vstep_u = __riscv_vadd_vx_u64m2(vid, (unsigned long long)step, vl);
            const vint64m2_t vstep = __riscv_vreinterpret_v_u64m2_i64m2(vstep_u);

            const vint64m2_t vtmp = __riscv_vadd_vv_i64m2(vabs, vstep, vl);
            const vint64m2_t vmod = __riscv_vrem_vx_i64m2(vtmp, 13, vl);
            const vint64m2_t vfactor = __riscv_vadd_vx_i64m2(vmod, 1, vl);
            const vint64m2_t vfactor_or_1 = __riscv_vmerge_vvm_i64m2(vone64, vfactor, m, vl);

            vprod = __riscv_vmul_vv_i64m2(vprod, vfactor_or_1, vl);

            step += chunk;
            j += chunk;
        }
    }

    int64_t prod_buf[vl];
    __riscv_vse64_v_i64m2(prod_buf, vprod, vl);

    long long product = 1;
    for (size_t k = 0; k < vl; ++k) {
        product *= (long long)prod_buf[k];
    }
    return product;
}
