/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0988
 * Dataset record id: teacher::codenet_22526420513efa6f_simple_seed::grounded_direct_v1
 * sample_id: codenet_22526420513efa6f_simple_seed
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
int collect_unmarked_indices(const unsigned char *num, int n, int *prime_out) {
    int count = 0;
    for (int i = 2; i <= n; ++i) {
        if (num[i] == 0) {
            prime_out[count] = i;
            count += 1;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_unmarked_indices(const unsigned char *num, int n, int *prime_out)
{
    if (n < 2) {
        return 0;
    }

    const size_t N = (size_t)n;
    size_t count = 0;
    size_t i = 2;

    while (i <= N) {
        size_t remaining = N - i + 1;
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        __riscv_vsetvl_e8mf4(vl);
        vuint8mf4_t vnum = __riscv_vle8_v_u8mf4(num + i, vl);
        vbool32_t m = __riscv_vmseq_vx_u8mf4_b32(vnum, 0, vl);
        size_t k = __riscv_vcpop_m_b32(m, vl);

        if (k != 0) {
            __riscv_vsetvl_e32m1(vl);
            vuint32m1_t vcomp = __riscv_vcompress_vm_u32m1(vind, m, vl);

            __riscv_vsetvl_e32m1(k);
            __riscv_vse32_v_u32m1((uint32_t *)(prime_out + count), vcomp, k);
            count += k;
        }

        i += vl;
    }

    return (int)count;
}
