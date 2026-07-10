/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3156
 * Dataset record id: teacher::codenet_77c3a315fc68e33b_simple_seed::grounded_direct_v1
 * sample_id: codenet_77c3a315fc68e33b_simple_seed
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
void prime(int n, int *p){
    for (int i = 0; i <= n; ++i){
        int ge2 = i >= 2;
        int odd = i & 1;
        int is_two = i == 2;
        int maybe_prime = ge2 & (odd | is_two);
        p[i] = 1 - maybe_prime;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime(int n, int *p)
{
    if (n < 0) return;

    int32_t *p32 = (int32_t *)p;

    if (n >= 0) p32[0] = 1;
    if (n >= 1) p32[1] = 1;
    if (n >= 2) p32[2] = 0;
    if (n <= 2) return;

    for (int i = 3; i <= n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t odd = __riscv_vand_vx_u32m1(idx, 1u, vl);
        vint32m1_t odd_i = __riscv_vreinterpret_v_u32m1_i32m1(odd);

        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vout = __riscv_vsub_vv_i32m1(ones, odd_i, vl);
        __riscv_vse32_v_i32m1(p32 + i, vout, vl);

        i += (int)vl;
    }
}
