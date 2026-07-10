/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0513
 * Dataset record id: teacher::codenet_0fd897cd6254f89d_variant_a::grounded_direct_v1
 * sample_id: codenet_0fd897cd6254f89d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_strided_quadruple_hits(const int *arr, int n, int stride, int target, int *bin_hits, int bin_count) {
    if (arr == 0 || bin_hits == 0 || n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    for (int b = 0; b < bin_count; ++b) {
        bin_hits[b] = 0;
    }

    int total = 0;
    const int *base = arr;

    for (int i = 0; i + 3 * stride < n; i += stride) {
        int vi = *(base + i);
        for (int j = i + stride; j + 2 * stride < n; j += stride) {
            int vij = vi + *(base + j);
            for (int k = j + stride; k + stride < n; k += stride) {
                int vijk = vij + *(base + k);
                for (int l = k + stride; l < n; l += stride) {
                    if (vijk + *(base + l) == target) {
                        ++total;
                        int bucket = ((i / stride) + (j / stride) + (k / stride) + (l / stride)) % bin_count;
                        bin_hits[bucket] += 1;
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_hits(const int *arr, int n, int stride, int target, int *bin_hits, int bin_count)
{
    if (arr == 0 || bin_hits == 0 || n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    for (int b = 0; b < bin_count; ++b) {
        bin_hits[b] = 0;
    }

    int total = 0;
    const int *base = arr;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t lane_cap = 256;
    uint8_t match_bytes[(lane_cap + 7) / 8];

    for (int i = 0, ii = 0; (long long)i + 3LL * (long long)stride < (long long)n; i += stride, ++ii) {
        int vi = *(base + i);
        for (int j = i + stride, jj = ii + 1; (long long)j + 2LL * (long long)stride < (long long)n; j += stride, ++jj) {
            int vij = vi + *(base + j);
            for (int k = j + stride, kk = jj + 1; (long long)k + (long long)stride < (long long)n; k += stride, ++kk) {
                int vijk = vij + *(base + k);
                int ijk_bucket_base = ii + jj + kk;

                for (int l = k + stride, ll = kk + 1; l < n; ) {
                    int remaining_steps =
                        (int)(((long long)(n - l) + (long long)stride - 1LL) / (long long)stride);
                    size_t avl = (size_t)remaining_steps;
                    if (avl > lane_cap) {
                        avl = lane_cap;
                    }
                    size_t vl = __riscv_vsetvl_e32m1(avl);

                    vint32m1_t lv = __riscv_vlse32_v_i32m1(base + l, byte_stride, vl);
                    vint32m1_t sumv = __riscv_vadd_vx_i32m1(lv, vijk, vl);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(sumv, target, vl);
                    size_t matches = __riscv_vcpop_m_b32(m, vl);
                    total += (int)matches;

                    if (matches) {
                        __riscv_vsm_v_b32(match_bytes, m, vl);
                        size_t bytes = (vl + 7u) >> 3;
                        for (size_t b = 0; b < bytes; ++b) {
                            uint8_t bits = match_bytes[b];
                            while (bits) {
                                unsigned bit = (unsigned)__builtin_ctz((unsigned)bits);
                                size_t lane = (b << 3) + (size_t)bit;
                                if (lane < vl) {
                                    int bucket = (ijk_bucket_base + ll + (int)lane) % bin_count;
                                    bin_hits[bucket] += 1;
                                }
                                bits &= (uint8_t)(bits - 1u);
                            }
                        }
                    }

                    l += (int)vl * stride;
                    ll += (int)vl;
                }
            }
        }
    }

    return total;
}
