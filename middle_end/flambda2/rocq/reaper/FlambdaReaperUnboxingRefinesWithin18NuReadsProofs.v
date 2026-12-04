(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)
(* [plain_reads] of FlambdaReaperUnboxingRefinesWithin12ReadsProofs.v for
   the tables of the compiler's schedule: its proof reads of least tables
   only that they are closed. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs FlambdaReaperFlowSpec FlambdaReaperRebuild
  FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin11Spec
  FlambdaReaperUnboxingRefinesWithin12Spec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs FlambdaReaperLeastProofs
  FlambdaReaperCallingConventions
  FlambdaReaperIndirectDeadFramesTraversalProofs
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10ShapeProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin11IsolatedProofs.
From OxCamlFlambda2 Require Import FlambdaReaperScheduleSpec
  FlambdaReaperUnboxingRefinesWithin12ReadsProofs.
Import ListNotations.

Theorem sched_plain_reads_nu (nu : node -> bool)
    (flag : reaper_preserve_direct_calls) (u : unit_interface)
    (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  unit_params_ok (pkn nu) e = true ->
  ∃ Dn : node -> Prop,
    (∀ w, Dn w ->
       (∀ fr, (w, fr) ∈ f_alias (traverse_unit flag u e) -> False)
       ∧ (∀ c fr, (c, w, fr) ∈ f_propagate (traverse_unit flag u e) ->
            s_has_usage (solution_of_tables T) c = false)
       ∧ (∀ c fr, (c, w, fr) ∈ f_alias_if_any_source (traverse_unit flag u e)
            -> False)
       ∧ (∀ i t, (w, i, t) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ b i, (b, i, w) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ f fr, (w, f, fr) ∈ f_constructor (traverse_unit flag u e) -> False)
       ∧ (∀ f b, (w, f, b) ∈ f_accessor (traverse_unit flag u e) -> Dn b))
    ∧ (∀ to_ f w, (to_, f, w) ∈ f_accessor (traverse_unit flag u e) ->
         is_return_field f = true ->
         s_has_usage (solution_of_tables T) to_ = true
         ∨ is_return_node (traverse_unit flag u e) to_ = true
         ∨ unread (traverse_unit flag u e) to_ = true ∨ Dn w
         ∨ nu to_ = true).
Proof.
  intros Hpu Hpr Hleast Hvu.
  set (S := solution_of_tables T).
  destruct (unit_reads nu S (Node_made 1) flag u e pdc eq_refl Hpu Hpr Hvu)
    as (Cn & Un & G & Htop).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound _ _ _
                (proj2 Hleast)) as Hcl.
  rewrite FlambdaReaperCallingConventions.traverse_unit_acc_facts in Hcl |- *.
  set (A := FlambdaReaperCallingConventions.traverse_unit_acc flag u e)
    in *.
  destruct G as (G1 & _).
  assert (Gc : ∀ g, g ∈ acc_facts A -> goodC Cn Un g)
    by (intros g Hg; exact (proj1 (G1 g Hg))).
  set (Fl := facts_of_list (acc_facts A)) in *.
  assert (Hany : ∀ x, Fact_any_usage x ∈ acc_facts A ->
            s_has_usage S x = true).
  { intros x Hx. apply (has_usage_any _ _ _ Hcl).
    apply (any_usage_input _ _ _ Hcl). cbn [graph_of_facts g_any_usage].
    exact (to_fol _ _ _ (fun fct => match fct with
                                     | Fact_any_usage x => [x]
                                     | _ => []
                                     end) x Hx (or_introl eq_refl)). }
  exists (fun w => ∃ id, s_has_usage S (Node_code_id id) = false ∧ Cn w id).
  split.
  - intros w (id & Hid & Hw).
    split; [ | split; [ | split; [ | split; [ | split; [ | split ] ] ] ] ].
    + intros fr Hin. apply fol_alias in Hin. apply (proj1 (Gc _ Hin)).
      exists id. exact Hw.
    + intros c fr Hin. apply fol_propagate in Hin.
      rewrite (proj1 (Gc _ Hin) id Hw). exact Hid.
    + intros c fr Hin. apply fol_if_any_source in Hin.
      apply (proj1 (Gc _ Hin)). exists id. exact Hw.
    + intros i t Hin. apply fol_parameter in Hin.
      apply (proj1 (Gc _ Hin)). exists id. exact Hw.
    + intros b i Hin. apply fol_parameter in Hin.
      apply (proj2 (Gc _ Hin)). exists id. exact Hw.
    + intros f fr Hin. apply fol_constructor in Hin.
      apply (proj1 (Gc _ Hin)). exists id. exact Hw.
    + intros f b Hin. apply fol_accessor in Hin.
      exists id. split; [ exact Hid | exact (proj1 (Gc _ Hin) id Hw) ].
  - intros to_ f w Hin Hf. apply fol_accessor in Hin.
    destruct (G1 _ Hin) as (_ & Ra & _).
    destruct f; try discriminate Hf. cbn [RA] in Ra.
    destruct Ra as [H | [H | [H | [(b & k & H) | [H | [(id & H1 & H2)
                   | [(c & nw & H1 & H2 & H3) | H]]]]]]].
    + left. exact H.
    + left. subst to_. exact (Hany _ Htop).
    + left. exact (Hany _ H).
    + right; left. unfold is_return_node. apply existsb_exists.
      exists (b, Field_return_of_call k, to_). split.
      * exact (to_fol _ _ _ (fun fct => match fct with
                                        | Fact_constructor b f x => [(b, f, x)]
                                        | _ => []
                                        end) _ H (or_introl eq_refl)).
      * cbn. apply node_eqb_refl.
    + right; right; left. exact (unread_of_good S (Node_made 1) Cn Un _ to_ Gc
      H).
    + destruct (s_has_usage S (Node_code_id id)) eqn:Eh.
      * left. apply (has_usage_any _ _ _ Hcl).
        apply (any_usage_use _ _ _ Hcl (Node_code_id id) to_ Eh).
        cbn [graph_of_facts g_use].
        exact (to_fol _ _ _ (fun fct => match fct with
                                         | Fact_use x y => [(x, y)]
                                         | _ => []
                                         end) _ H1 (or_introl eq_refl)).
      * right; right; right; left. exists id.
        split; [ exact Eh | exact H2 ].
    + left.
      pose proof (Hany c H1) as Hc.
      assert (Hn : s_has_usage S nw = true).
      { apply (has_usage_accessor _ _ _ Hcl c Field_code_id_of_call_witness
                 nw Hc).
        cbn [graph_of_facts g_accessor].
        exact (to_fol _ _ _ (fun fct => match fct with
                                         | Fact_accessor x f y => [(x, f, y)]
                                         | _ => []
                                         end) _ H2 (or_introl eq_refl)). }
      apply (has_usage_accessor _ _ _ Hcl nw
               (Field_call_witness Unknown_arity_code_pointer) to_ Hn).
      cbn [graph_of_facts g_accessor].
      exact (to_fol _ _ _ (fun fct => match fct with
                                       | Fact_accessor x f y => [(x, f, y)]
                                       | _ => []
                                       end) _ H3 (or_introl eq_refl)).
    + right; right; right; right. exact H.
Qed.
