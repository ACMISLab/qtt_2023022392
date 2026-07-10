/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2852
 * Dataset record id: teacher::codenet_68c107e686a72fdb_simple_seed::grounded_direct_v1
 * sample_id: codenet_68c107e686a72fdb_simple_seed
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
int extract_digits_reset_max(int n, int m, int *restrict nums) {
    int max = n;
    for (int i = 0; i < m; ++i) {
        nums[i] = max % 10;
        max /= 10;
    }
    max = 0;
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_digits_reset_max(int n, int m, int *restrict nums)
{
    int max = n;
    if (m <= 0) return 0;

    int i = 0;
    while (i < m && max != 0) {
        nums[i] = max % 10;
        max /= 10;
        ++i;
    }

    if (i < m) {
        int32_t *p = (int32_t *)(nums + i);
        size_t nrem = (size_t)(m - i);
        while (nrem) {
            size_t vl = __riscv_vsetvl_e32m8(nrem);
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(p, vz, vl);
            p += vl;
            nrem -= vl;
        }
    }

    return 0;
}
