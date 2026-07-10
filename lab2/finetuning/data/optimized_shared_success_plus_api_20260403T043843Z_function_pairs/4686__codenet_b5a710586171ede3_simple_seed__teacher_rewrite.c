/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4686
 * Dataset record id: teacher::codenet_b5a710586171ede3_simple_seed::grounded_direct_v1
 * sample_id: codenet_b5a710586171ede3_simple_seed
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
int is_prime(int n) {
    int i;
    int *pn = &n;
    if (*(pn + 0) == 2) return 1;
    if (*(pn + 0) == 1 || (*(pn + 0) % 2) == 0) return 0;
    for (i = 3; i * i <= *(pn + 0); i += 2) {
        if ((*(pn + 0) % i) == 0) return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime(int n)
{
    if (n == 2) return 1;
    if (n == 1 || (n % 2) == 0) return 0;
    if (n < 0) return 1;

    uint32_t x = (uint32_t)n;
    uint32_t root = 0;
    uint32_t bit = 1u << 30;
    while (bit > x) bit >>= 2;
    while (bit != 0) {
        if (x >= root + bit) {
            x -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    int limit = (int)root;

    uint32_t un = (uint32_t)n;
    for (int i = 3; i <= limit; ) {
        size_t remaining = (size_t)(((limit - i) >> 1) + 1);
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        if (vl == 0) break;

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, 2u, vl);
        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(voff, (uint32_t)i, vl);

        vuint32m1_t vn = __riscv_vmv_v_x_u32m1(un, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vn, vdiv, vl);

        vbool32_t m = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
        if (__riscv_vfirst_m_b32(m, vl) >= 0) return 0;

        i += (int)(2u * (uint32_t)vl);
    }

    return 1;
}
