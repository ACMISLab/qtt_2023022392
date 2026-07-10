/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4128
 * Dataset record id: teacher::codenet_9e5dae3b4d312581_variant_a::grounded_direct_v1
 * sample_id: codenet_9e5dae3b4d312581_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int stride_prune_prefix_sum(const int *src, int n, unsigned char *alive, int *prefix) {
    int running = 0;
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        alive[i] = 1u;
        prefix[i] = 0;
    }

    alive[0] = 0u;
    if (n > 1) {
        alive[1] = 0u;
    }

    for (int i = 2; i < n; ++i) {
        if (alive[i]) {
            running += src[i];
            for (int j = i + i; j < n; j += i) {
                if (alive[j] && src[j] <= src[i]) {
                    alive[j] = 0u;
                }
            }
        }
        prefix[i] = running;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prune_prefix_sum(const int *src, int n, unsigned char *alive, int *prefix)
{
    int running = 0;
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1u, vl);
        __riscv_vse8_v_u8m1(alive + i, vone, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(prefix + i, vzero, vl);
        i += (int)vl;
    }

    alive[0] = 0u;
    if (n > 1) {
        alive[1] = 0u;
    }

    for (int i = 2; i < n; ++i) {
        if (alive[i]) {
            running += src[i];
            for (int j = i + i; j < n; j += i) {
                if (alive[j] && src[j] <= src[i]) {
                    alive[j] = 0u;
                }
            }
        }
        prefix[i] = running;
    }

    return running;
}
