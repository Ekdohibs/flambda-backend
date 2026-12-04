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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresUsageSpec.v. Nothing
   here needs review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperRebuild FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresLinkSpec
  FlambdaReaperUnboxingRefinesClosuresReadSpec
  FlambdaReaperUnboxingRefinesClosuresPairedSpec
  FlambdaReaperUnboxingRefinesClosuresUsageSpec.
From OxCamlFlambda2 Require FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesClosuresUnknownProofs
  FlambdaReaperUnboxingRefinesClosuresPairedProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module P.
  Import FlambdaReaperSolutionProofs.
  Abbreviation node_eqb_refl := node_eqb_refl (only parsing).
  Abbreviation node_eqb_eq := node_eqb_eq (only parsing).
  Abbreviation field_eqb_refl := field_eqb_refl (only parsing).
  Abbreviation field_eqb_eq := field_eqb_eq (only parsing).
End P.

Module U.
  Import FlambdaReaperUnboxingRefinesClosuresUnknownProofs.
  Abbreviation repr_upx_link_within_up := repr_upx_link_within_up
    (only parsing).
End U.

Module PP.
  Import FlambdaReaperUnboxingRefinesClosuresPairedProofs.
  Abbreviation upx_usage_link_of_tables := upx_usage_link_of_tables
    (only parsing).
End PP.

(* The code that the usages bring to [n]: a constructor of the facts
   gives an allocation [x] a witness [w], [n] is a usage of [x] or [x] has
   any usage, and another names the code of [w]. *)
Lemma usage_code_spec (F : facts) (T : tables) (known : bool) (n : node)
    (id : code_id) :
  usage_code F T known n id = true ->
  ∃ x w,
    (x, Field_call_witness
          (if known then Known_arity_code_pointer
           else Unknown_arity_code_pointer), w) ∈ f_constructor F
    ∧ (mem_pair x n (t_usages T) || mem_node x (t_any_usage T)) = true
    ∧ (w, Field_code_id_of_call_witness, Node_code_id id) ∈ f_constructor F.
Proof.
  unfold usage_code. intros H.
  apply existsb_exists in H as ([[x rel] w] & Hc1 & H).
  apply andb_true_iff in H as [H Hw]. apply andb_true_iff in H as [Hrel Hu].
  apply P.field_eqb_eq in Hrel. subst rel.
  apply existsb_exists in Hw as ([[w' rel'] c] & Hc2 & Hw).
  apply andb_true_iff in Hw as [Hw Hc]. apply andb_true_iff in Hw as [Hw Hr].
  apply P.node_eqb_eq in Hw, Hc. apply P.field_eqb_eq in Hr. subst.
  exists x, w. auto.
Qed.

Theorem usage_link_reach_in_table : usage_link_reach_in_table_statement.
Proof.
  intros up cc F T e Hlive Hlink.
  unfold upx_reach_in_table. apply forallb_forall. intros ap Hin.
  destruct (ap_callee ap) as [f | | ] eqn:Ec; try reflexivity.
  destruct (ap_call_kind ap) eqn:Ek; try reflexivity.
  pose proof (Hlive ap f Hin Ec Ek) as Hl.
  unfold upx_usage_link in Hlink. rewrite forallb_forall in Hlink.
  specialize (Hlink ap Hl). rewrite Ec, Ek in Hlink.
  apply forallb_forall. intros [id md] _. cbn beta iota.
  destruct (up id) eqn:Hup; [ | reflexivity ].
  destruct (usage_reach F T false f id) eqn:Hr; [ | reflexivity ].
  cbn [andb negb orb].
  apply usage_code_spec in Hr as (x & w & Hc1 & Hu & Hc2).
  rewrite forallb_forall in Hlink. specialize (Hlink _ Hc1).
  cbn beta iota in Hlink. rewrite P.field_eqb_refl, Hu in Hlink.
  cbn [andb negb orb] in Hlink.
  rewrite forallb_forall in Hlink. specialize (Hlink _ Hc2).
  cbn beta iota in Hlink. rewrite P.node_eqb_refl, P.field_eqb_refl in Hlink.
  cbn [andb negb orb] in Hlink. rewrite Hup in Hlink. exact Hlink.
Qed.

Theorem repr_usage_reach_within_up : repr_usage_reach_within_up_statement.
Proof.
  intros nr up is_local F T cc code_deps dominated to_unbox tcr Fu Tu e
    Hin Hrepr.
  exact (U.repr_upx_link_within_up nr up is_local F T cc code_deps dominated
           to_unbox tcr (usage_reach Fu Tu) (usage_rem Fu Tu) e Hin Hrepr).
Qed.

Theorem repr_usage_link_within_up : repr_usage_link_within_up_statement.
Proof.
  intros nr up is_local F T cc code_deps dominated to_unbox tcr e Hlive
    Hlink Hrepr.
  exact (repr_usage_reach_within_up nr up is_local F T cc code_deps
           dominated to_unbox tcr F T e
           (usage_link_reach_in_table up cc F T e Hlive Hlink) Hrepr).
Qed.

Theorem repr_usage_tables_within_up :
  repr_usage_tables_within_up_statement.
Proof.
  intros flag is_local u e T cc nr up code_deps dominated to_unbox tcr F
    Hslots Hfrag Hclosed Hcc Hlive Hrepr.
  apply (repr_usage_link_within_up nr up is_local F T cc code_deps dominated
           to_unbox tcr e Hlive); [ | exact Hrepr ].
  exact (PP.upx_usage_link_of_tables flag is_local u e T cc up Hslots Hfrag
           Hclosed Hcc).
Qed.

Theorem usage_class_any_source_example :
  usage_class_any_source_example_statement.
Proof.
  unfold usage_class_any_source_example_statement. cbv zeta.
  repeat match goal with |- _ ∧ _ => split end;
    first
      [ exists 40; exists no_reads; vm_compute; reflexivity
      | vm_compute; reflexivity ].
Qed.

Theorem usage_class_closed_example : usage_class_closed_example_statement.
Proof.
  unfold usage_class_closed_example_statement. cbv zeta.
  repeat match goal with |- _ ∧ _ => split end; vm_compute; reflexivity.
Qed.
