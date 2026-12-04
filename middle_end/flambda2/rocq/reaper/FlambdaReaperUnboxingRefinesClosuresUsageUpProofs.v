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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresUsageUpSpec.v.
   Nothing here needs review.

   [flow_run] of the run of the first rebuilt unit with the code read off
   its usages ([first_flow_usage]): the code of a closure that a callee
   holds, and of the closure of a partial application, by
   FlambdaReaperUnboxingRefinesClosuresUsageRunProofs.v; what is left of
   an over-application, as
   FlambdaReaperUnboxingRefinesClosuresOverProofs.first_flow_o has it.
   With the link, the class is within [repr_up_unboxing_nr]
   (FlambdaReaperUnboxingRefinesClosuresUnknownProofs
   .repr_upx_link_within_up), and the statements are those of
   FlambdaReaperUnboxingRefinesClosuresUpProofs.v, with that [flow_run]
   given to the relation of the two rebuilds
   (FlambdaReaperUnboxingRefinesClosuresProofs
   .rebuild_repr_up_modes_with_refines_cc). The example is computed. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresUsageSpec
  FlambdaReaperUnboxingRefinesClosuresUsageRunSpec
  FlambdaReaperUnboxingRefinesClosuresUsageUpSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesClosuresSimProofs
  FlambdaReaperUnboxingRefinesClosuresProofs
  FlambdaReaperUnboxingRefinesClosuresUnknownProofs
  FlambdaReaperUnboxingRefinesClosuresUsageRunProofs
  FlambdaReaperUnboxingRefinesReach2Proofs
  FlambdaReaperUnboxingRefinesReach3Proofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperFlowProofs
  FlambdaReaperLocalFieldsProofs FlambdaReaperLeastProofs
  FlambdaReaperTypes FlambdaReaperTypesSpec FlambdaReaperTypesProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module RSP.
  Import FlambdaReaperUnboxingRefinesClosuresSimProofs.
  Abbreviation flow_run := flow_run (only parsing).
End RSP.
Module RCP.
  Import FlambdaReaperUnboxingRefinesClosuresProofs.
  Abbreviation rebuild_repr_up_modes_with_refines_cc :=
    rebuild_repr_up_modes_with_refines_cc (only parsing).
End RCP.
Module UKP.
  Import FlambdaReaperUnboxingRefinesClosuresUnknownProofs.
  Abbreviation repr_upx_link_within_up := repr_upx_link_within_up
    (only parsing).
End UKP.
Module URP.
  Import FlambdaReaperUnboxingRefinesClosuresUsageRunProofs.
  Abbreviation run_closure_usage_sol := run_closure_usage_sol
    (only parsing).
  Abbreviation run_partial_usage_sol := run_partial_usage_sol
    (only parsing).
End URP.
Module R2P.
  Import FlambdaReaperUnboxingRefinesReach2Proofs.
  Abbreviation run_flows_called2 := run_flows_called2 (only parsing).
End R2P.
Module R3P.
  Import FlambdaReaperUnboxingRefinesReach3Proofs.
  Abbreviation run_rem_used := run_rem_used (only parsing).
  Abbreviation step_rem_ok_mono := step_rem_ok_mono (only parsing).
  Abbreviation rem_used_reach := rem_used_reach (only parsing).
End R3P.
Module TP.
  Import FlambdaReaperTypesProofs.
  Abbreviation rebuild_cc_with_types_refines_observably_local :=
    rebuild_cc_with_types_refines_observably_local (only parsing).
End TP.

(* ======================================================================== *)
(* The flow of the run of the first rebuilt unit                            *)
(* ======================================================================== *)

Lemma first_flow_usage (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e1 : expr)
    (T1 : tables) :
  is_local_slots_only is_local ->
  in_heap_fragment e1 = true ->
  check_closed is_local (traverse_unit flag u e1) T1 = true ->
  check_local_reads_used is_local (traverse_unit flag u e1) T1 = true ->
  RSP.flow_run
    (fun b f id => usage_reach_run (traverse_unit flag u e1) T1 b f id = true)
    (fun id : code_id => rem_reach (traverse_unit flag u e1) T1 id = true)
    (State e1 [] [] empty_static_env empty_heap no_reads).
Proof.
  intros Hslots Hfrag1 Hclosed1 Hlrs1 n s Hrun.
  pose proof (check_closed_sound is_local _ _ Hclosed1) as Hc1.
  pose proof (FlambdaReaperLocalFieldsProofs.check_local_reads_used_sound
                is_local _ _ Hlrs1) as Hl1.
  split.
  - intros ap f v Hap Hf Hv. split.
    + intros cl applied aa ->.
      destruct (R2P.run_flows_called2 flag is_local u e1 T1 n Hslots Hfrag1
                  Hc1 Hl1)
        as (located & cds & _ & _ & Hflows).
      rewrite Hrun in Hflows. destruct Hflows as (_ & _ & Hpa).
      destruct (Hpa f _ Hv) as ((id & slots & c & Hcl & Hc & Hlt & _) & _).
      exists id, slots, c. exact (conj Hcl (conj Hc Hlt)).
    + intros id slots. split; intros Hclo; unfold usage_reach_run;
        apply orb_true_iff.
      * left.
        exact (URP.run_closure_usage_sol flag is_local u e1 T1 n s ap f v id
                 slots Hslots Hfrag1 Hc1 Hl1 Hrun Hap Hf Hv Hclo).
      * destruct v as [c | code vs0 | slot decls vs | sym | tag fields
                       | elements | contents | l | cl applied aa];
          try (left;
               exact (URP.run_closure_usage_sol flag is_local u e1 T1 n s ap
                        f _ id slots Hslots Hfrag1 Hc1 Hl1 Hrun Hap Hf Hv
                        Hclo)).
        right. cbn [negb andb].
        exact (URP.run_partial_usage_sol flag is_local u e1 T1 n s ap f cl
                 applied aa id slots Hslots Hfrag1 Hc1 Hl1 Hrun Hap Hf Hv
                 Hclo).
  - pose proof (R3P.run_rem_used flag is_local u e1 T1 n Hslots Hfrag1 Hc1
                  Hl1) as Hrem.
    rewrite Hrun in Hrem.
    exact (R3P.step_rem_ok_mono _ _ s
             (R3P.rem_used_reach (traverse_unit flag u e1) T1) Hrem).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem rebuild_repr_usage_link_refines_cc :
  rebuild_repr_usage_link_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hslots
    Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hlink Hcheck.
  exact (RCP.rebuild_repr_up_modes_with_refines_cc None flag is_local u e
           T cc dominated to_unbox tcr pdc nr
           (usage_reach_run
              (traverse_unit flag u (first_rebuild flag u e T cc pdc)) T1)
           (rem_reach
              (traverse_unit flag u (first_rebuild flag u e T cc pdc)) T1)
           up Hslots Hfrag Hclosed
           (UKP.repr_upx_link_within_up nr up is_local _ T cc _ dominated
              to_unbox tcr _ _ e Hlink Hrepr)
           Hcheck
           (first_flow_usage flag is_local u _ T1 Hslots Hfrag1 Hclosed1
              Hlrs1)).
Qed.

Theorem rebuild_repr_usage_link_local :
  rebuild_repr_usage_link_local_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hslots
    Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hclosed1
    Hlrs1 Hrepr Hlink Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cc pdc Hslots Hfrag Hany Hrk Hwf Hone
              Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_repr_usage_link_refines_cc flag is_local u e T T1 cc
              dominated to_unbox tcr pdc nr up Hslots Hfrag Hclosed Hfrag1
              Hclosed1 Hlrs1 Hrepr Hlink Hcheck)).
Qed.

Theorem rebuild_repr_usage_link_observably :
  rebuild_repr_usage_link_observably_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hslots
    Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hclosed1
    Hlrs1 Hrepr Hlink Hcheck.
  exact (rebuild_repr_usage_link_local flag is_local u e T T1 cc dominated
           to_unbox tcr pdc nr up Hslots Hfrag Hany Hrk Hwf Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hlink Hcheck).
Qed.

Theorem rebuild_repr_usage_link_with_types_refines_cc :
  rebuild_repr_usage_link_with_types_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr b nr up Hslots
    Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hlink Hcheck.
  exact (RCP.rebuild_repr_up_modes_with_refines_cc
           (FlambdaReaperTypes.subkinds_of_context
              (FlambdaReaperTypes.plain_context is_local
                 (traverse_unit flag u e) T [])
              (unit_code_deps flag u e) e)
           flag is_local u e T cc dominated to_unbox tcr b nr
           (usage_reach_run
              (traverse_unit flag u
                 (FlambdaReaperTypesSpec.first_rebuild_with_types flag
                    is_local u e T cc b))
              T1)
           (rem_reach
              (traverse_unit flag u
                 (FlambdaReaperTypesSpec.first_rebuild_with_types flag
                    is_local u e T cc b))
              T1)
           up Hslots Hfrag Hclosed
           (UKP.repr_upx_link_within_up nr up is_local _ T cc _ dominated
              to_unbox tcr _ _ e Hlink Hrepr)
           Hcheck
           (first_flow_usage flag is_local u _ T1 Hslots Hfrag1 Hclosed1
              Hlrs1)).
Qed.

Theorem rebuild_repr_usage_link_with_types_local :
  rebuild_repr_usage_link_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr b nr up Hleast
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hrepr Hlink Hcheck.
  exact (refines_observably_refines _ _ _
           (TP.rebuild_cc_with_types_refines_observably_local
              flag is_local u e T [] cc b Hleast Hslots Hfrag Hany Hrk Hwf
              Hdist Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_repr_usage_link_with_types_refines_cc flag is_local u e T
              T1 cc dominated to_unbox tcr b nr up Hslots Hfrag Hclosed Hfrag1
              Hclosed1 Hlrs1 Hrepr Hlink Hcheck)).
Qed.

Theorem rebuild_repr_usage_link_with_types_observably :
  rebuild_repr_usage_link_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr b nr up Hleast
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hrepr Hlink Hcheck.
  exact (rebuild_repr_usage_link_with_types_local flag is_local u e T T1 cc
           dominated to_unbox tcr b nr up Hleast Hslots Hfrag Hany Hrk Hwf
           Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hlink Hcheck).
Qed.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Theorem usage_up_example : usage_up_example_statement.
Proof.
  unfold usage_up_example_statement. cbv zeta.
  split;
    [ apply (FlambdaReaperLeastProofs.compute_least_sound _ _ 40);
      vm_compute; reflexivity | ].
  split;
    [ apply (FlambdaReaperLeastProofs.compute_least_sound _ _ 40);
      vm_compute; reflexivity | ].
  repeat match goal with |- _ ∧ _ => split end; vm_compute; reflexivity.
Qed.
