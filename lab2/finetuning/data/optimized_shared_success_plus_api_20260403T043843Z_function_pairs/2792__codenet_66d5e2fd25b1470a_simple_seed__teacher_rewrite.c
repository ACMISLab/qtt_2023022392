/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2792
 * Dataset record id: teacher::codenet_66d5e2fd25b1470a_simple_seed::grounded_direct_v1
 * sample_id: codenet_66d5e2fd25b1470a_simple_seed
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
int simple_seed(const int *restrict taro, int t_size, const int *restrict hanako, int h_size) {
    int t_total = 0;
    int h_total = 0;
    for (int i = 0; i < t_size; ++i) {
        t_total += taro[i];
    }
    for (int i = 0; i < h_size; ++i) {
        h_total += hanako[i];
    }
    int diff = h_total - t_total;
    if (diff % 2 != 0) {
        return -1;
    }
    return diff;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict taro, int t_size, const int *restrict hanako, int h_size)
{
    int t_total = 0;
    int h_total = 0;

    if (t_size > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)t_size);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        int i = 0;
        while (i < t_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(t_size - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(taro + i, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            i += (int)vl;
        }

        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, z, vlmax);
        int32_t out;
        __riscv_vse32_v_i32m1(&out, red, (size_t)1);
        t_total = (int)out;
    }

    if (h_size > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)h_size);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        int i = 0;
        while (i < h_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h_size - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(hanako + i, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            i += (int)vl;
        }

        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, z, vlmax);
        int32_t out;
        __riscv_vse32_v_i32m1(&out, red, (size_t)1);
        h_total = (int)out;
    }

    int diff = h_total - t_total;
    if ((diff & 1) != 0) {
        return -1;
    }
    return diff;
}
