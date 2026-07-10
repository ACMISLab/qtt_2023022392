/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3755
 * Dataset record id: teacher::codenet_907264d1deef407f_variant_a::grounded_direct_v1
 * sample_id: codenet_907264d1deef407f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_fp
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
int build_stride_pivot_ring(const float *v, int n, int stride, int *pivot, float *variation) {
    if (!v || !pivot || n <= 0 || stride <= 0) {
        if (variation) {
            *variation = 0.0f;
        }
        return 0;
    }

    int k = 0;
    for (int i = 0; i < n; ++i) {
        while (k >= 2) {
            int a = pivot[k - 2];
            int b = pivot[k - 1];
            int c = i;

            float ay = v[a * stride];
            float by = v[b * stride];
            float cy = v[c * stride];

            float cross = (float)(b - a) * (cy - ay) - (by - ay) * (float)(c - a);
            if (cross > 0.0f) {
                break;
            }
            --k;
        }
        pivot[k++] = i;
    }

    int split = k + 1;
    for (int i = n - 2; i >= 0; --i) {
        while (k >= split) {
            int a = pivot[k - 2];
            int b = pivot[k - 1];
            int c = i;

            float ay = v[a * stride];
            float by = v[b * stride];
            float cy = v[c * stride];

            float cross = (float)(b - a) * (cy - ay) - (by - ay) * (float)(c - a);
            if (cross > 0.0f) {
                break;
            }
            --k;
        }
        pivot[k++] = i;
    }

    if (k > 1) {
        --k;
    }

    float tv = 0.0f;
    if (k > 1) {
        for (int i = 1; i < k; ++i) {
            float d = v[pivot[i] * stride] - v[pivot[i - 1] * stride];
            tv += (d < 0.0f) ? -d : d;
        }
        float d = v[pivot[0] * stride] - v[pivot[k - 1] * stride];
        tv += (d < 0.0f) ? -d : d;
    }

    if (variation) {
        *variation = tv;
    }
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_pivot_ring(const float *v, int n, int stride, int *pivot, float *variation)
{
    if (!v || !pivot || n <= 0 || stride <= 0) {
        if (variation) {
            *variation = 0.0f;
        }
        return 0;
    }

    void *malloc(size_t);
    void free(void *);

    float ys_local[1024];
    float *ys = 0;
    int ys_heap = 0;
    if (n <= (int)(sizeof(ys_local) / sizeof(ys_local[0]))) {
        ys = ys_local;
    } else {
        ys = (float *)malloc((size_t)n * sizeof(float));
        ys_heap = (ys != 0);
    }

    int k = 0;
    float tv = 0.0f;

    if (ys) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vy = __riscv_vlse32_v_f32m1(v + (ptrdiff_t)i * stride, byte_stride, vl);
            __riscv_vse32_v_f32m1(ys + i, vy, vl);
            i += (int)vl;
        }

        for (int i = 0; i < n; ++i) {
            while (k >= 2) {
                int a = pivot[k - 2];
                int b = pivot[k - 1];
                int c = i;

                float ay = ys[a];
                float by = ys[b];
                float cy = ys[c];

                float cross = (float)(b - a) * (cy - ay) - (by - ay) * (float)(c - a);
                if (cross > 0.0f) {
                    break;
                }
                --k;
            }
            pivot[k++] = i;
        }

        int split = k + 1;
        for (int i = n - 2; i >= 0; --i) {
            while (k >= split) {
                int a = pivot[k - 2];
                int b = pivot[k - 1];
                int c = i;

                float ay = ys[a];
                float by = ys[b];
                float cy = ys[c];

                float cross = (float)(b - a) * (cy - ay) - (by - ay) * (float)(c - a);
                if (cross > 0.0f) {
                    break;
                }
                --k;
            }
            pivot[k++] = i;
        }

        if (k > 1) {
            --k;
        }

        if (k > 1) {
            for (int i = 1; i < k; ++i) {
                float d = ys[pivot[i]] - ys[pivot[i - 1]];
                tv += (d < 0.0f) ? -d : d;
            }
            float d = ys[pivot[0]] - ys[pivot[k - 1]];
            tv += (d < 0.0f) ? -d : d;
        }

        if (ys_heap) {
            free(ys);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            while (k >= 2) {
                int a = pivot[k - 2];
                int b = pivot[k - 1];
                int c = i;

                float ay = v[a * stride];
                float by = v[b * stride];
                float cy = v[c * stride];

                float cross = (float)(b - a) * (cy - ay) - (by - ay) * (float)(c - a);
                if (cross > 0.0f) {
                    break;
                }
                --k;
            }
            pivot[k++] = i;
        }

        int split = k + 1;
        for (int i = n - 2; i >= 0; --i) {
            while (k >= split) {
                int a = pivot[k - 2];
                int b = pivot[k - 1];
                int c = i;

                float ay = v[a * stride];
                float by = v[b * stride];
                float cy = v[c * stride];

                float cross = (float)(b - a) * (cy - ay) - (by - ay) * (float)(c - a);
                if (cross > 0.0f) {
                    break;
                }
                --k;
            }
            pivot[k++] = i;
        }

        if (k > 1) {
            --k;
        }

        if (k > 1) {
            for (int i = 1; i < k; ++i) {
                float d = v[pivot[i] * stride] - v[pivot[i - 1] * stride];
                tv += (d < 0.0f) ? -d : d;
            }
            float d = v[pivot[0] * stride] - v[pivot[k - 1] * stride];
            tv += (d < 0.0f) ? -d : d;
        }
    }

    if (variation) {
        *variation = tv;
    }
    return k;
}
