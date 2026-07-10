/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5304
 * Dataset record id: teacher::codenet_d2c438007403bea0_simple_seed::grounded_direct_v1
 * sample_id: codenet_d2c438007403bea0_simple_seed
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
int clear_column_run_if_long(int *fie, int W, int cols, int i, int j, int *res)
{
    int f = fie[j * cols + i];
    int cnt = 0;
    for (int k = j; k < W && fie[k * cols + i] == f; ++k) {
        cnt++;
    }
    if (cnt > 2) {
        for (int k = j; k < W && fie[k * cols + i] == f; ++k) {
            int idx = k * cols + i;
            *res += fie[idx];
            fie[idx] = 0;
        }
        return 1;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_column_run_if_long(int *fie, int W, int cols, int i, int j, int *res)
{
    int f = fie[j * cols + i];
    int cnt = 0;

    long bstride = (long)cols * (long)sizeof(int32_t);

    int k = j;
    int *cur = fie + j * cols + i;

    while (k < W) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(W - k));
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)cur, bstride, vl);
        vbool32_t mm = __riscv_vmsne_vx_i32m1_b32(v, (int32_t)f, vl);
        long pos = __riscv_vfirst_m_b32(mm, vl);
        if (pos < 0) {
            cnt += (int)vl;
            k += (int)vl;
            cur += (int)vl * cols;
        } else {
            cnt += (int)pos;
            break;
        }
    }

    if (cnt > 2) {
        int run_end = j + cnt;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)cnt);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        k = j;
        cur = fie + j * cols + i;

        while (k < run_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(run_end - k));

            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)cur, bstride, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);

            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)cur, bstride, z, vl);

            k += (int)vl;
            cur += (int)vl * cols;
        }

        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, acc0, vlmax);
        int32_t tmp[1];
        __riscv_vse32_v_i32m1(tmp, red, 1);
        *res += (int)tmp[0];
        return 1;
    }

    return 0;
}
