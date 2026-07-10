/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5533
 * Dataset record id: teacher::codenet_dbfb17f68183a646_simple_seed::grounded_direct_v1
 * sample_id: codenet_dbfb17f68183a646_simple_seed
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
int simple_seed(int n, int L, char *restrict out) {
    int keta = 1;
    int tmp = n;
    while (tmp != 0) {
        tmp /= 10;
        keta++;
    }

    int i = 0;
    for (; i <= (L - keta); ++i) {
        out[i] = '0';
    }
    out[i] = '\0';
    return i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, int L, char *restrict out)
{
    int keta = 1;
    int tmp = n;
    while (tmp != 0) {
        tmp /= 10;
        keta++;
    }

    int limit = L - keta;
    int len = (limit >= 0) ? (limit + 1) : 0;

    int i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(len - i));
        vuint8m1_t v0 = __riscv_vmv_v_x_u8m1((unsigned char)'0', vl);
        __riscv_vse8_v_u8m1((unsigned char *)(out + i), v0, vl);
        i += (int)vl;
    }

    out[len] = '\0';
    return len;
}
