/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5649
 * Dataset record id: teacher::codenet_e515805751cc7e55_simple_seed::grounded_direct_v1
 * sample_id: codenet_e515805751cc7e55_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int simple_seed(int M, int N, const int data[N][M], int sum[M]) {
    int num = 0;
    for (int i = 0; i < M; i++) {
        sum[i] = 0;
        for (int j = 0; j < N; j++) {
            sum[i] += data[j][i];
        }
        if (sum[i] <= N / 2) {
            sum[i] = N - sum[i];
        }
        num += sum[i];
    }
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int M, int N, const int data[N][M], int sum[M])
{
    int32_t *sum32 = (int32_t *)(void *)sum;
    const int half = N / 2;

    for (int i = 0; i < M;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(M - i));

        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
        for (int j = 0; j < N; ++j) {
            const int32_t *rowp = (const int32_t *)(const void *)data[j] + i;
            vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
        }

        vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vsum, (int32_t)half, vl);
        vint32m1_t vflip = __riscv_vrsub_vx_i32m1(vsum, (int32_t)N, vl);
        vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vsum, vflip, m_le, vl);
        __riscv_vse32_v_i32m1(sum32 + i, vadj, vl);

        i += (int)vl;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < M;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(M - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(sum32 + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vred, 1);
    return (int)out[0];
}
