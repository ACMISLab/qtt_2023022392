/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2091
 * Dataset record id: teacher::codenet_4b657e48da943453_simple_seed::grounded_direct_v1
 * sample_id: codenet_4b657e48da943453_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int count_column_majority(int row, int r, int c, const int *pan) {
    if (row == r) {
        int cnt = 0;
        for (int j = 0; j < c; j++) {
            int a = 0;
            for (int i = 0; i < r; i++) {
                if (pan[i * c + j] == 1) {
                    a++;
                }
            }
            int ano = r - a;
            cnt += (ano > a) ? ano : a;
        }
        return cnt;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_column_majority(int row, int r, int c, const int *pan)
{
    if (row != r) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const int vlmax_i = (int)vlmax;

    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int j = 0;
    for (; j + vlmax_i <= c; j += vlmax_i) {
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < r; ++i) {
            const int32_t *base = (const int32_t *)(pan + (size_t)i * (size_t)c + (size_t)j);
            vint32m1_t v = __riscv_vle32_v_i32m1(base, vlmax);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);
            vone = __riscv_vadd_vx_i32m1_m(m, vone, 1, vlmax);
        }

        vint32m1_t vano = __riscv_vrsub_vx_i32m1(vone, r, vlmax);
        vint32m1_t vmaj = __riscv_vmax_vv_i32m1(vone, vano, vlmax);
        vint64m2_t vmaj64 = __riscv_vwadd_vx_i64m2(vmaj, 0, vlmax);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vmaj64, vlmax);
    }

    long long tail = 0;
    for (; j < c; ++j) {
        int a = 0;
        for (int i = 0; i < r; ++i) {
            a += (pan[(size_t)i * (size_t)c + (size_t)j] == 1);
        }
        int ano = r - a;
        tail += (long long)((ano > a) ? ano : a);
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vinit, vlmax);
    int64_t tmp[1];
    __riscv_vse64_v_i64m1(tmp, vred, 1);
    return (int)((long long)tmp[0] + tail);
}
