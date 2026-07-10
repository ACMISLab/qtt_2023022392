/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1471
 * Dataset record id: teacher::codenet_351094b53f0fb802_simple_seed::grounded_direct_v1
 * sample_id: codenet_351094b53f0fb802_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int isPrime(const int *x) {
    int v = x[0];
    int prime = v > 1;
    for (int i = 2; i <= v / i; ++i) {
        prime &= (v % i) != 0;
    }
    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isPrime(const int *x)
{
    int v = x[0];
    if (v <= 1) {
        return 0;
    }

    int max_i = 1;
    for (int t = 2; t <= v / t; ++t) {
        max_i = t;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vfound = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 2; i <= max_i; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_i - i + 1));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vv = __riscv_vmv_v_x_u32m1((uint32_t)v, vl);

        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vv, vdiv, vl);
        vbool32_t mdiv = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);
        vfound = __riscv_vmerge_vxm_u32m1(vfound, 1, mdiv, vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vfound, vzero, vlmax);
    uint32_t found = __riscv_vmv_x_s_u32m1_u32(vsum);
    return found == 0;
}
