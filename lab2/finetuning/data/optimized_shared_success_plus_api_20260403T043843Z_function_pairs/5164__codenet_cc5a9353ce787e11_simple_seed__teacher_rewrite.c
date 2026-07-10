/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5164
 * Dataset record id: teacher::codenet_cc5a9353ce787e11_simple_seed::grounded_direct_v1
 * sample_id: codenet_cc5a9353ce787e11_simple_seed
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
void eratosthenes_init(int pMAX, _Bool *restrict is_prim) {
    for (int i = 0; i < pMAX; ++i) {
        is_prim[i] = 1;
    }
    if (pMAX > 0) {
        is_prim[0] = 0;
    }
    if (pMAX > 1) {
        is_prim[1] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratosthenes_init(int pMAX, _Bool *restrict is_prim)
{
    if (pMAX > 0) {
        unsigned char *p = (unsigned char *)(void *)is_prim;
        size_t remaining = (size_t)pMAX;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t v1 = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vse8_v_u8m1(p, v1, vl);
            p += vl;
            remaining -= vl;
        }
    }

    if (pMAX > 0) {
        is_prim[0] = 0;
    }
    if (pMAX > 1) {
        is_prim[1] = 0;
    }
}
