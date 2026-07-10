/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0642
 * Dataset record id: teacher::codenet_035ace23f15428f7_simple_seed::grounded_direct_v1
 * sample_id: codenet_035ace23f15428f7_simple_seed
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
int queue_linear_copy(const char *a, int n, char *queue_buf, char *out) {
    int i;
    int head = 0;
    int tail = 0;

    for (i = 0; i < n; ++i) {
        queue_buf[tail] = a[i];
        ++tail;
    }

    while (1) {
        if (head >= tail) {
            break;
        }
        out[head] = queue_buf[head];
        ++head;
    }

    return head;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int queue_linear_copy(const char *a, int n, char *queue_buf, char *out) {
    if (n <= 0) {
        return 0;
    }

    const char *src1 = a;
    char *dst1 = queue_buf;
    if ((dst1 > src1) && (dst1 < src1 + n)) {
        for (int i = 0; i < n; ++i) {
            dst1[i] = src1[i];
        }
    } else {
        size_t i = 0;
        while (i < (size_t)n) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)n - i);
            vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(src1 + i), vl);
            __riscv_vse8_v_u8m8((uint8_t *)(dst1 + i), v, vl);
            i += vl;
        }
    }

    const char *src2 = queue_buf;
    char *dst2 = out;
    if ((dst2 > src2) && (dst2 < src2 + n)) {
        for (int i = 0; i < n; ++i) {
            dst2[i] = src2[i];
        }
    } else {
        size_t i = 0;
        while (i < (size_t)n) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)n - i);
            vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(src2 + i), vl);
            __riscv_vse8_v_u8m8((uint8_t *)(dst2 + i), v, vl);
            i += vl;
        }
    }

    return n;
}
