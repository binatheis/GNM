# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GNM v4 perception wrappers shipped by the AudioRig fork.

The public upstream repository documents these models on Hugging Face but did
not yet publish the `gnm.prediction` package at the time of this sync. This
package contains a small, dependency-light GMR (GNM Mesh Regressor) wrapper
that follows the public model-card API. LiteRT is imported lazily, so the core
NumPy wheel remains free of heavyweight dependencies until GMR is used.
"""
