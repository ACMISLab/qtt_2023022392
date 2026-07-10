/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2438
 * Dataset record id: teacher::codenet_5855c79925a06a36_simple_seed::grounded_direct_v1
 * sample_id: codenet_5855c79925a06a36_simple_seed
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
void simple_seed(const int *arr, int *map_counts)
{
    for (int i = 1; i < 31; ++i) {
        map_counts[i] = 0;
    }
    for (int i = 0; i < 28; ++i) {
        map_counts[arr[i]] += 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const int *arr, int *map_counts)
{
    int saved0 = map_counts[0];

    for (int k = 0; k < 28; ++k) {
        int v = arr[k];
        if ((unsigned)v > 30u) {
            map_counts[v] += 1;
        }
    }

    int bucket = 0;
    while (bucket <= 30) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(30 - bucket + 1));

        vuint32m8_t idx = __riscv_vid_v_u32m8(vl);
        idx = __riscv_vadd_vx_u32m8(idx, (uint32_t)bucket, vl);
        vuint32m8_t counts = __riscv_vmv_v_x_u32m8(0, vl);

        for (int k = 0; k < 28; ++k) {
            int v = arr[k];
            if ((unsigned)(v - bucket) < (unsigned)vl) {
                vbool4_t m = __riscv_vmseq_vx_u32m8_b4(idx, (uint32_t)v, vl);
                counts = __riscv_vadd_vx_u32m8_m(m, counts, 1u, vl);
            }
        }

        __riscv_vse32_v_u32m8((uint32_t *)(map_counts + bucket), counts, vl);
        bucket += (int)vl;
    }

    map_counts[0] += saved0;
}
