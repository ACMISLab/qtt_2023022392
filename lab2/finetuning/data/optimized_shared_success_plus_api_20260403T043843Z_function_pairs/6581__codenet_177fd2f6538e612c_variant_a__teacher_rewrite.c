/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6581
 * Dataset record id: teacher::codenet_177fd2f6538e612c_variant_a::typed_lane_retry_v1
 * sample_id: codenet_177fd2f6538e612c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
void swap_buffer_scalar(void *a, void *b, unsigned long val_size)
{
    unsigned long i = 0;
    unsigned char *p = (unsigned char *)a;
    unsigned char *q = (unsigned char *)b;
    while (i < val_size) {
        unsigned char tmp = p[i];
        p[i] = q[i];
        q[i] = tmp;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void swap_buffer_scalar(void *a, void *b, unsigned long val_size)
{
    unsigned char *p = (unsigned char *)a;
    unsigned char *q = (unsigned char *)b;

    if (p == q || val_size == 0) {
        return;
    }

    uintptr_t pa = (uintptr_t)p;
    uintptr_t qa = (uintptr_t)q;
    int overlap = 1;

    if (pa <= UINTPTR_MAX - (uintptr_t)val_size && qa <= UINTPTR_MAX - (uintptr_t)val_size) {
        uintptr_t pend = pa + (uintptr_t)val_size;
        uintptr_t qend = qa + (uintptr_t)val_size;
        overlap = (pa < qend) && (qa < pend);
    }

    if (!overlap) {
        unsigned long i = 0;
        while (i < val_size) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(val_size - i));
            vuint8m8_t vp = __riscv_vle8_v_u8m8((const uint8_t *)(p + i), vl);
            vuint8m8_t vq = __riscv_vle8_v_u8m8((const uint8_t *)(q + i), vl);
            __riscv_vse8_v_u8m8((uint8_t *)(p + i), vq, vl);
            __riscv_vse8_v_u8m8((uint8_t *)(q + i), vp, vl);
            i += (unsigned long)vl;
        }
        return;
    }

    unsigned long i = 0;
    while (i < val_size) {
        unsigned char tmp = p[i];
        p[i] = q[i];
        q[i] = tmp;
        i++;
    }
}
