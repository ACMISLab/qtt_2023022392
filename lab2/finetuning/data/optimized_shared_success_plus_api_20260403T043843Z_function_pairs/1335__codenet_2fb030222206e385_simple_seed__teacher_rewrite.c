/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1335
 * Dataset record id: teacher::codenet_2fb030222206e385_simple_seed::grounded_direct_v1
 * sample_id: codenet_2fb030222206e385_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int find_min_sum_row(const int *d, int m, int inf) {
    if (m < 0 || d == 0) return -1;
    int n = m + 1;
    int num = -1;
    long long t = 0x7fffffffffffffffLL;
    long long tmp = 0;
    for (int idx = 0; idx < n * n; idx++) {
        int i = idx / n;
        int j = idx % n;
        int v = d[idx];
        if (i != j && v != inf) tmp += v;
        if (j == n - 1) {
            if (tmp < t) {
                t = tmp;
                num = i;
            }
            tmp = 0;
        }
    }
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_min_sum_row(const int *d, int m, int inf)
{
    if (m < 0 || d == 0) return -1;

    int n = m + 1;
    int num = -1;
    long long t = 0x7fffffffffffffffLL;

    for (int i = 0; i < n; i++) {
        const int *row = d + (ptrdiff_t)i * (ptrdiff_t)n;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);

            vbool32_t m_not_inf = __riscv_vmsne_vx_i32m1_b32(v, inf, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
            vbool32_t m_not_diag = __riscv_vmsne_vx_u32m1_b32(vcol, (uint32_t)i, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m_not_inf, m_not_diag, vl);

            vint32m1_t v_in = __riscv_vmerge_vxm_i32m1(v, 0, m, vl);
            vint64m2_t vw = __riscv_vwadd_vx_i64m2(v_in, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vw, vl);
            j += (int)vl;
        }

        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, (size_t)1), vlmax);
        int64_t tmp = 0;
        __riscv_vse64_v_i64m1(&tmp, vred, (size_t)1);

        if (tmp < t) {
            t = tmp;
            num = i;
        }
    }

    return num;
}
