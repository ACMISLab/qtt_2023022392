/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2822
 * Dataset record id: teacher::codenet_67a847f319c66b16_simple_seed::grounded_direct_v1
 * sample_id: codenet_67a847f319c66b16_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void update_maxsum_if_ready(int x, int N, int M, const int *data, int *sum, int *maxsum) {
    if (x != N) {
        return;
    }

    int num = 0;
    for (int i = 0; i < M; ++i) {
        int col_sum = 0;
        for (int j = 0; j < N; ++j) {
            col_sum += data[j * M + i];
        }
        if (col_sum <= N / 2) {
            col_sum = N - col_sum;
        }
        sum[i] = col_sum;
        num += col_sum;
    }

    if (num > *maxsum) {
        *maxsum = num;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_maxsum_if_ready(int x, int N, int M, const int *data, int *sum, int *maxsum)
{
    if (x != N) {
        return;
    }

    if (M <= 0) {
        if (0 > *maxsum) {
            *maxsum = 0;
        }
        return;
    }

    for (int i = 0; i < M; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(M - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(sum + i), vz, vl);
        i += (int)vl;
    }

    for (int j = 0; j < N; ++j) {
        const int *row = data + j * M;
        for (int i = 0; i < M; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(M - i));
            vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(sum + i), vl);
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
            __riscv_vse32_v_i32m1((int32_t *)(sum + i), vacc, vl);
            i += (int)vl;
        }
    }

    int num = 0;
    int half = N / 2;
    for (int i = 0; i < M; ++i) {
        int col_sum = sum[i];
        if (col_sum <= half) {
            col_sum = N - col_sum;
        }
        sum[i] = col_sum;
        num += col_sum;
    }

    if (num > *maxsum) {
        *maxsum = num;
    }
}
