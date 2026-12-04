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

(* The proofs of FlambdaReaperUnboxingRefinesWithin20Spec.v. Nothing here
   needs review.

   The flow. [run_flows_called2_b] is
   FlambdaReaperUnboxingRefinesReach2Proofs.run_flows_called2 with one
   more conjunct: every code that the unit binds has a code dep in the
   run ([static_names_edges] gives each a code dep, of which the run's
   [cds] holds the pair). So an allocation that may come to [f], with
   the closure dep of code [id], is one that [flow_reach_b] reads when
   [B] is the code that the unit binds ([alloc_reach_b], the route of
   FlambdaReaperUnboxingRefinesReachProofs.alloc_reach: the disjunct of
   any source is read only where [id] has no code dep, so is not in
   [B]); a closure is at such an allocation
   (FlambdaReaperUnboxingRefinesReach2Proofs.closure_alloc), and a
   partial application at the allocation of a chain of witnesses of
   unknown arity, which [flow_reach_ub] reads as [flow_reach_u] does
   ([partial_reach_b], a copy of [partial_reach]). The flow of the first
   rebuilt unit with [flow_reach2_b] and [B] the code it binds then holds
   at each call of its run on its own ([first_flow2_b_ok]).

   The flow of the unit takes in that of the first rebuilt unit, at the
   variables with a use: renamed ([flow_reach2_b_ren], as
   FlambdaReaperUnboxingRefinesWithin2Proofs.flow_reach2_ren, [B] being
   the same on both sides and code ids renamed to themselves) and from
   the tables with poison to the unit's ([flow_reach2_b_used], as
   FlambdaReaperUnboxingRefinesWithin3Proofs.flow_reach2_used); so
   [positions_reach_b_covered], as
   FlambdaReaperUnboxingRefinesWithin14Proofs.positions_used_reach_covered.

   The statements are those of
   FlambdaReaperUnboxingRefinesWithin17Proofs.v and
   FlambdaReaperUnboxingRefinesWithin18Proofs.v, by the general forms
   [ret_tables_flow3_wk_g] and [ret_tables_never_wk_g] of
   FlambdaReaperUnboxingRefinesWithin17Proofs.v with these two
   properties of the flow. The examples are computed: the premises that
   are tests are one test on each unit, computed once. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaSemanticsProofs
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaWellKindedSpec
  FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs FlambdaReaperLeast
  FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesOverSpec
  FlambdaReaperUnboxingRefinesOver1Spec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesReachProofs
  FlambdaReaperUnboxingRefinesReach2Proofs
  FlambdaReaperUnboxingRefinesCallsProofs FlambdaReaperPartialGroupsProofs
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesUnitFlowProofs
  FlambdaReaperLeastSpec FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin15Spec
  FlambdaReaperUnboxingRefinesWithin16Spec
  FlambdaReaperUnboxingRefinesWithin17Spec
  FlambdaReaperUnboxingRefinesWithin18Spec
  FlambdaReaperScheduleSpec FlambdaReaperNoLeastSpec
  FlambdaReaperUnboxingRefinesWithin19Spec
  FlambdaReaperUnboxingRefinesWithin20Spec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperLocalFieldsProofs
  FlambdaReaperCallingConventionsSpec FlambdaReaperCallingConventionsProofs
  FlambdaReaperNeverReturnsSpec
  FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaReaperUnboxingRefinesWithin2Proofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin14Proofs
  FlambdaReaperUnboxingRefinesWithin15Proofs
  FlambdaReaperUnboxingRefinesWithin16UnderProofs
  FlambdaReaperUnboxingRefinesWithin17Proofs
  FlambdaReaperUnboxingRefinesWithin18Proofs
  FlambdaReaperScheduleProofs.
Import ListNotations.

Import FlambdaReaperFlowProofs.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module CCP.
  Import FlambdaReaperCallingConventionsProofs.
  Abbreviation rebuild_cc_refines_observably_local :=
    rebuild_cc_refines_observably_local (only parsing).
End CCP.
Module CSP.
  Import FlambdaReaperUnboxingRefinesCallsSimProofs.
  Abbreviation flow_ok := flow_ok (only parsing).
End CSP.
Module R2P.
  Import FlambdaReaperUnboxingRefinesReach2Proofs.
  Abbreviation closure_alloc := closure_alloc (only parsing).
End R2P.
Module W2P.
  Import FlambdaReaperUnboxingRefinesWithin2Proofs.
  Abbreviation code_of_witness_ren := code_of_witness_ren (only parsing).
  Abbreviation alloc_unknown_code_ren :=
    alloc_unknown_code_ren (only parsing).
  Abbreviation sources_ren := sources_ren (only parsing).
  Abbreviation any_source_ren := any_source_ren (only parsing).
  Abbreviation in_pull_node := in_pull_node (only parsing).
  Abbreviation in_pull_pair := in_pull_pair (only parsing).
  Abbreviation renamed_code_id := renamed_code_id (only parsing).
  Abbreviation renamed_variable := renamed_variable (only parsing).
End W2P.
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation any_source_used := any_source_used (only parsing).
  Abbreviation facts_poison_graph := facts_poison_graph (only parsing).
  Abbreviation poison_graph := poison_graph (only parsing).
End W3P.
Module W14P.
  Import FlambdaReaperUnboxingRefinesWithin14Proofs.
  Abbreviation positions_closed := positions_closed (only parsing).
  Abbreviation positions_used_reach_covered :=
    positions_used_reach_covered (only parsing).
End W14P.
Module W15P.
  Import FlambdaReaperUnboxingRefinesWithin15Proofs.
  Abbreviation cc_positions_within := cc_positions_within (only parsing).
  Abbreviation traverse_arguments_called :=
    traverse_arguments_called (only parsing).
  Abbreviation traverse_parameters_sourced :=
    traverse_parameters_sourced (only parsing).
End W15P.
Module W16U.
  Import FlambdaReaperUnboxingRefinesWithin16UnderProofs.
  Abbreviation alone := alone (only parsing).
End W16U.
Module W17P.
  Import FlambdaReaperUnboxingRefinesWithin17Proofs.
  Abbreviation well_formed_code_closed := well_formed_code_closed
    (only parsing).
  Abbreviation ret_tables_flow3_wk_g := ret_tables_flow3_wk_g (only parsing).
  Abbreviation ret_tables_never_wk_g := ret_tables_never_wk_g (only parsing).
End W17P.
Module W18P.
  Import FlambdaReaperUnboxingRefinesWithin18Proofs.
  Abbreviation sched_cc_positions_within :=
    sched_cc_positions_within (only parsing).
End W18P.
Module SP.
  Import FlambdaReaperScheduleProofs.
  Abbreviation inflate_schedule := inflate_schedule (only parsing).
End SP.
Module X.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation no_local := no_local (only parsing).
  Abbreviation interface := interface (only parsing).
End X.

(* ======================================================================== *)
(* The flow of the first rebuilt unit                                       *)
(* ======================================================================== *)

(* [run_flows_called2], with every code that the unit binds having a code
   dep in the run. *)
Lemma run_flows_called2_b (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (n : nat) :
  is_local_slots_only is_local ->
  in_heap_fragment e = true ->
  closed is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  local_reads_used is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  ∃ (located : location -> option node) (cds : finite_map code_dep),
    (∀ (id : code_id) (cd : code_dep),
       lookup id cds = Some cd ->
       known_witness_edges (graph_of_facts (traverse_unit flag u e)) id cd)
    ∧ NoDup (map fst cds)
    ∧ (∀ id : code_id,
         id ∈ static_names code_ids_of_binding e -> id ∈ map fst cds)
    ∧ match run n (State e [] [] empty_static_env empty_heap no_reads) with
      | Step s =>
        state_flows (graph_of_facts (traverse_unit flag u e))
          (solution_of_tables T) (unit_kept e)
          (called_by (graph_of_facts (traverse_unit flag u e)) cds) located s
        ∧ code_chains (graph_of_facts (traverse_unit flag u e)) cds
            (state_statics s)
        ∧ env_pa_ok (state_statics s) (state_vars s)
      | _ => True
      end.
Proof.
  intros Hlocal Hfrag Hc Hlrs.
  destruct (traverse_unit_facts_heap flag u e True Hfrag (or_introl I))
    as (noted & deps & cds & He0 & Hconsts & Himported & _ & Hdeps & Hnd
        & Hkeys).
  set (G := graph_of_facts (traverse_unit flag u e)) in *.
  set (sol := solution_of_tables T) in *.
  pose proof (static_names_edges G noted deps cds (unit_kept e)
                (unit_codes e) (static_names symbols_of_binding e)
                True True) as [Hnames _].
  destruct (Hnames e None (unit_conts u) He0) as [Hsym_names Hcode_names].
  assert (Hcds : ∀ (id : code_id) (cd : code_dep),
            lookup id cds = Some cd -> known_witness_edges G id cd).
  { intros id cd Hl.
    assert (Hid : id ∈ static_names code_ids_of_binding e).
    { apply Hkeys. apply (in_map fst (cds) (id, cd)).
      exact (lookup_in _ _ _ Hl). }
    destruct (Hcode_names id Hid) as (c & _ & Hcode).
    destruct c as [params mc ret exn metadata body].
    destruct Hcode as (cd' & Hin' & Hw & _).
    rewrite (lookup_nodup_in _ _ _ Hnd Hin') in Hl. injection Hl as <-.
    exact Hw. }
  assert (Hbound : ∀ id : code_id,
            id ∈ static_names code_ids_of_binding e -> id ∈ map fst cds).
  { intros id Hid.
    destruct (Hcode_names id Hid) as (c & _ & Hcode).
    destruct c as [params mc ret exn metadata body].
    destruct Hcode as (cd' & Hin' & _).
    exact (in_map fst cds (id, cd') Hin'). }
  assert (Hunit_syms : ∀ s : symbol,
            among s (static_names symbols_of_binding e) = true ->
            may_come_from sol (Node_symbol s) (Node_symbol s)).
  { intros s Hs. apply among_In in Hs.
    destruct (Hsym_names s Hs) as (const & Hb).
    destruct const as [ | slot syms decls vs | t fields | | | ];
      simpl in Hb; try contradiction.
    - destruct Hb as (Hslot & Hdep & _). unfold is_bound in Hslot.
      destruct (lookup slot decls) as [id | ] eqn:Hl; [ | discriminate Hslot ].
      exact (called_alloc is_local G sol cds Hc Hcds _ _
               (Hdeps _ (Hdep id eq_refl))).
    - destruct Hb as (_ & His & _).
      exact (alloc_self is_local G sol Hc _ _ _ His
               (as_hs _ _ _ Hc _ (any_source_input _ _ _ Hc _ Hconsts))).
    - exact (boxed_self is_local G sol Hc Hconsts _ _ Hb).
    - exact (any_source_self is_local G sol Hc _
               (alias_consts_any_source is_local G sol Hc Hconsts _ Hb)).
    - destruct elements as [ | element elements ].
      + exact (any_source_self is_local G sol Hc _
                 (alias_consts_any_source is_local G sol Hc Hconsts _ Hb)).
      + destruct Hb as (_ & His & _).
        exact (alloc_self is_local G sol Hc _ _ _ His
                 (as_hs _ _ _ Hc _ (any_source_input _ _ _ Hc _ Hconsts))).
  }
  assert (Hsyms : ∀ s : symbol,
            noted s -> may_come_from sol (Node_symbol s) (Node_symbol s)).
  { intros s Hs.
    destruct (among s (static_names symbols_of_binding e)) eqn:Hunit;
      [ exact (Hunit_syms s Hunit) | ].
    apply (may_come_from_self is_local G sol _ Hc).
    exact (any_source_input _ _ _ Hc _ (Himported s Hs Hunit)). }
  destruct (located_exists n (State e [] [] empty_static_env empty_heap
                                no_reads))
    as (located & Hloc).
  exists located, cds.
  split; [ exact Hcds | split; [ exact Hnd | split; [ exact Hbound | ] ] ].
  pose proof (WithLocal.run_flow_invariant is_local G sol noted deps cds
                (unit_kept e) (unit_codes e) (static_names symbols_of_binding e)
                u True located True Hc Hlocal Hconsts Hsyms Hunit_syms Hdeps
                Hnd Hcds (fun _ => Hlrs) n _ Hloc
                (WithLocal.initial_flow_invariant G sol noted deps cds
                   (unit_kept e) (unit_codes e)
                   (static_names symbols_of_binding e) u True located True e
                   He0)
                ltac:(apply initial_heap_ok))
    as Hrun.
  destruct (run n (State e [] [] empty_static_env empty_heap no_reads))
    as [s | k vs hp rd | ]; [ | exact I | exact I ].
  destruct Hrun as [Hinv [Hheap _]].
  destruct (WithLocal.flow_invariant_flows _ _ _ _ _ _ _ _ _ _ _ _ _ Hinv)
    as (Hvars & Hconts & Hst).
  split; [ exact (conj Hvars (conj Hconts (conj Hst Hheap))) | ].
  destruct Hinv as (ctx & ce & _ & _ & _ & _ & _ & _ & Hcodes & Hpa).
  split; [ | exact (proj1 Hpa) ].
  intros id c Hl Htup. specialize (Hcodes id c Hl).
  destruct c as [params mc ret exn md body].
  destruct Hcodes as (_ & cd & Hin & _ & Hch & _).
  exists cd. split; [ exact Hin | ]. exact (Hch Htup).
Qed.

(* The code of the closure of a partial application that [f] holds is in
   [flow_reach_ub] of [f], as in [partial_reach]. *)
Lemma partial_reach_b (is_local : field -> bool) (F1 : facts) (T1 : tables)
    (B : list code_id) (cds : finite_map code_dep)
    (keep : value_slot -> bool)
    (located : location -> option node) (S : static_env) (f : variable)
    (cl : value) (applied : list value) (aa : arity) (id : code_id)
    (slots : list (value_slot * value)) :
  closed is_local (graph_of_facts F1) (solution_of_tables T1) ->
  (∀ (id' : code_id) (cd : code_dep),
     lookup id' cds = Some cd ->
     known_witness_edges (graph_of_facts F1) id' cd) ->
  NoDup (map fst cds) ->
  statics_flow (graph_of_facts F1) (solution_of_tables T1) keep
    (called_by (graph_of_facts F1) cds) located S ->
  code_chains (graph_of_facts F1) cds S ->
  pa_ok S (Value_partial_application cl applied aa) ->
  flows (graph_of_facts F1) (solution_of_tables T1) keep
    (called_by (graph_of_facts F1) cds) located
    (Value_partial_application cl applied aa) (Node_variable f) ->
  closure_of S cl = Some (id, slots) ->
  flow_reach_ub F1 T1 B f id = true.
Proof.
  intros Hc Hcds Hnd Hst Hchains Hpa Hfl Hclo.
  set (G := graph_of_facts F1) in *.
  set (sol := solution_of_tables T1) in *.
  destruct Hpa as (Hun & _ & _).
  destruct Hun as (id' & slots' & c & Hclo' & Hc' & Hlt & Htup).
  rewrite Hclo in Hclo'. injection Hclo' as <- <-.
  destruct (Hchains id c Hc' Htup) as (cd & Hin & Hlenw & Hch).
  pose proof (lookup_nodup_in _ _ _ Hnd Hin) as Hcd.
  cbn [flows] in Hfl.
  destruct Hfl as (m & ws & Hflcl & Hlen & Hchain & _ & Hend & _).
  destruct (R2P.closure_alloc G sol keep _ located S cl m id slots Hst Hflcl
              Hclo)
    as (a & Ham & Hcalled).
  unfold called_by, closure_dep_facts in Hcalled. cbn in Hcalled.
  rewrite Hcd in Hcalled. destruct Hcalled as (_ & _ & Hunk).
  pose proof (Hcds id cd Hcd) as (_ & _ & _ & _ & Hany).
  assert (Hhs : s_has_source sol (Node_code_id id) = true)
    by exact (as_hs _ _ _ Hc _ (any_source_input _ _ _ Hc _ Hany)).
  assert (Hne : code_params_arity c <> [])
    by (intros E; rewrite E in Hlt; cbn [length] in Hlt; lia).
  remember (at_least_one_group
              (group_by_parameter (code_params_arity c) (cd_params cd)))
    as groups eqn:Hgroups.
  assert (Hglen : length groups = length (code_params_arity c)).
  { rewrite Hgroups, (group_by_parameter_groups _ _ Hne).
    rewrite length_group_by_sizes, length_arity_sizes. reflexivity. }
  destruct (cd_unknown_arity_call_witnesses cd) as [ | w0 wrest] eqn:Hws.
  { exfalso. cbn [length] in Hlenw. rewrite Hglen in Hlenw.
    destruct (code_params_arity c); [ exact (Hne eq_refl) | ].
    discriminate Hlenw. }
  destruct groups as [ | g0 grest].
  { exfalso. cbn [length] in Hglen. destruct (code_params_arity c);
      [ exact (Hne eq_refl) | discriminate Hglen ]. }
  destruct (chain_reach is_local G sol id (cd_return cd) (cd_exn cd)
              (combine (g0 :: grest) (w0 :: wrest)) Hc Hch Hhs ws
              (fun y => may_come_from sol y m) 0 a w0 g0 Hchain Ham
              (Hunk w0 eq_refl) eq_refl)
    as (y' & W' & first' & Hy' & Hcons' & Hnth).
  { rewrite length_combine, Hlenw, Nat.min_id. cbn [Nat.add].
    rewrite Hlen. rewrite <- Hglen in Hlt. exact Hlt. }
  destruct (code_chain_nth G _ _ _ _ _ _ _ Hch Hnth) as (_ & Hcode' & _).
  destruct (Hend y' Hy') as (_ & Hsrc & _).
  unfold flow_reach_ub, flow_reach_b.
  destruct Hsrc as [Has | Hsrc].
  { cbn [sol solution_of_tables s_any_source] in Has. rewrite Has.
    reflexivity. }
  cbn [sol solution_of_tables s_sources] in Hsrc.
  apply mem_pair_In in Hsrc.
  apply orb_true_iff. right. apply existsb_exists.
  exists (Node_variable f, y'). split; [ exact Hsrc | ].
  rewrite node_eqb_refl. cbn [andb].
  unfold alloc_unknown_code. apply existsb_exists.
  exists (y', Field_call_witness Unknown_arity_code_pointer, W').
  split; [ exact Hcons' | ].
  rewrite node_eqb_refl, field_eqb_refl. cbn [andb].
  apply existsb_exists.
  exists (W', Field_code_id_of_call_witness, Node_code_id id).
  split; [ exact Hcode' | ].
  rewrite !node_eqb_refl, field_eqb_refl. reflexivity.
Qed.

(* An allocation [a] that may come to [f], with the closure dep of the
   code [id], is one that [flow_reach_b] reads, where the code of [B] has
   a code dep in the run. *)
Lemma alloc_reach_b (F1 : facts) (T1 : tables) (B : list code_id)
    (cds : finite_map code_dep) (a : node) (f : variable) (id : code_id) :
  (∀ (id' : code_id) (cd : code_dep),
     lookup id' cds = Some cd ->
     known_witness_edges (graph_of_facts F1) id' cd) ->
  (∀ id' : code_id, id' ∈ B -> id' ∈ map fst cds) ->
  may_come_from (solution_of_tables T1) a (Node_variable f) ->
  called_by (graph_of_facts F1) cds a id ->
  flow_reach_b F1 T1 B f id = true.
Proof.
  intros Hcds HB (_ & Hsrc & _) Hcalled. unfold flow_reach_b.
  destruct Hsrc as [Has | Hsrc].
  - cbn [solution_of_tables s_any_source] in Has. rewrite Has. reflexivity.
  - cbn [solution_of_tables s_sources] in Hsrc.
    apply mem_pair_In in Hsrc.
    apply orb_true_iff. right. apply existsb_exists.
    exists (Node_variable f, a). split; [ exact Hsrc | ].
    rewrite node_eqb_refl. cbn [andb].
    unfold called_by, closure_dep_facts in Hcalled. cbn in Hcalled.
    unfold alloc_has_code_b. apply existsb_exists.
    destruct (lookup id cds) as [cd | ] eqn:Hcd.
    + destruct Hcalled as (_ & Hkw & _).
      exists (a, Field_call_witness Known_arity_code_pointer,
              cd_known_arity_call_witness cd).
      split; [ exact Hkw | ].
      rewrite node_eqb_refl, field_eqb_refl. cbn [andb].
      apply orb_true_iff. right. apply existsb_exists.
      destruct (Hcds id cd Hcd) as (_ & _ & _ & Hcode & _).
      exists (cd_known_arity_call_witness cd, Field_code_id_of_call_witness,
              Node_code_id id).
      split; [ exact Hcode | ].
      rewrite !node_eqb_refl, field_eqb_refl. reflexivity.
    + destruct Hcalled as (w & Hany & Hkw).
      exists (a, Field_call_witness Known_arity_code_pointer, w).
      split; [ exact Hkw | ].
      rewrite node_eqb_refl, field_eqb_refl. cbn [andb].
      assert (Hnb : among id B = false).
      { destruct (among id B) eqn:E; [ | reflexivity ].
        exfalso. apply among_In in E.
        exact (lookup_none_not_in id cds Hcd (HB id E)). }
      rewrite Hnb. cbn [negb andb].
      apply orb_true_iff. left. apply mem_node_In. exact Hany.
Qed.

(* The code of a closure that [f] holds is in [flow_reach_b] of [f]. *)
Lemma closure_reach_b (F1 : facts) (T1 : tables) (B : list code_id)
    (cds : finite_map code_dep) (keep : value_slot -> bool)
    (located : location -> option node) (vars : env) (S : static_env)
    (f : variable) (v : value) (id : code_id)
    (slots : list (value_slot * value)) :
  (∀ (id' : code_id) (cd : code_dep),
     lookup id' cds = Some cd ->
     known_witness_edges (graph_of_facts F1) id' cd) ->
  (∀ id' : code_id, id' ∈ B -> id' ∈ map fst cds) ->
  env_flows (graph_of_facts F1) (solution_of_tables T1) keep
    (called_by (graph_of_facts F1) cds) located vars ->
  statics_flow (graph_of_facts F1) (solution_of_tables T1) keep
    (called_by (graph_of_facts F1) cds) located S ->
  lookup f vars = Some v -> closure_of S v = Some (id, slots) ->
  flow_reach_b F1 T1 B f id = true.
Proof.
  intros Hcds HB Hvars Hst Hf Hclo.
  destruct (R2P.closure_alloc _ _ keep _ located S v (Node_variable f) id
              slots Hst (Hvars f v Hf) Hclo)
    as (a & Ham & Hcalled).
  exact (alloc_reach_b F1 T1 B cds a f id Hcds HB Ham Hcalled).
Qed.

(* The flow of the first rebuilt unit, read off its own analysis with the
   code it binds, holds at each call of its run on its own. *)
Lemma first_flow2_b_ok (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e1 : expr)
    (T1 : tables) :
  is_local_slots_only is_local ->
  in_heap_fragment e1 = true ->
  closed is_local (graph_of_facts (traverse_unit flag u e1))
    (solution_of_tables T1) ->
  local_reads_used is_local (graph_of_facts (traverse_unit flag u e1))
    (solution_of_tables T1) ->
  ∀ (n : nat) (s : state),
    run n (W16U.alone e1) = Step s ->
    CSP.flow_ok
      (fun b f id =>
         flow_reach2_b (traverse_unit flag u e1) T1
           (static_names code_ids_of_binding e1) b f id
         = true)
      s.
Proof.
  intros Hslots Hfrag1 Hc1 Hlr1 n s Hrun ap f v id slots0 _ _ Hf.
  set (F1 := traverse_unit flag u e1) in *.
  set (B := static_names code_ids_of_binding e1).
  destruct (run_flows_called2_b flag is_local u e1 T1 n Hslots Hfrag1 Hc1
              Hlr1)
    as (located & cds & Hcds & Hnd & HB & Hflows).
  fold F1 B in Hcds, HB, Hflows.
  unfold W16U.alone in Hrun. rewrite Hrun in Hflows.
  destruct Hflows as ((Hvars & _ & Hst & _) & Hchains & Hpa).
  assert (Hclosure :
    ∀ (v0 : value) (id0 : code_id) (slots1 : list (value_slot * value)),
      lookup f (state_vars s) = Some v0 ->
      closure_of (state_statics s) v0 = Some (id0, slots1) ->
      flow_reach_b F1 T1 B f id0 = true)
    by (intros v0 id0 slots1 Hf0 Hclo0;
        exact (closure_reach_b F1 T1 B cds (unit_kept e1) located
                 (state_vars s) (state_statics s) f v0 id0 slots1 Hcds HB
                 Hvars Hst Hf0 Hclo0)).
  split; intros Hclo; cbn [flow_reach2_b].
  - exact (Hclosure v id slots0 Hf Hclo).
  - destruct v as [c | code vs0 | slot decls vs | sym | tag fields
                   | elements | contents | l | cl applied aa];
      try (unfold flow_reach_ub; rewrite (Hclosure _ id slots0 Hf Hclo);
           reflexivity).
    exact (partial_reach_b is_local F1 T1 B cds (unit_kept e1) located
             (state_statics s) f cl applied aa id slots0 Hc1 Hcds Hnd Hst
             Hchains (Hpa f _ Hf) (Hvars f _ Hf) Hclo).
Qed.

(* ======================================================================== *)
(* The flow of the unit takes in that of the first rebuilt unit            *)
(* ======================================================================== *)

(* [flow_reach2_b] brings no more code than [flow_reach2]. *)
Lemma alloc_has_code_b_le (F1 : facts) (B : list code_id) (a : node)
    (id : code_id) :
  alloc_has_code_b F1 B a id = true -> alloc_has_code F1 a id = true.
Proof.
  unfold alloc_has_code_b, alloc_has_code. intros H.
  apply existsb_exists in H as ([[b rel] w] & Hin & Hp).
  apply existsb_exists. exists (b, rel, w). split; [ exact Hin | ].
  apply andb_true_iff in Hp as [Hp Hw].
  apply andb_true_iff. split; [ exact Hp | ].
  apply orb_true_iff in Hw as [Hw | Hw]; apply orb_true_iff;
    [ left; apply andb_true_iff in Hw as [_ Hw]; exact Hw
    | right; exact Hw ].
Qed.

Lemma flow_reach_b_le (F1 : facts) (T1 : tables) (B : list code_id)
    (f : variable) (id : code_id) :
  flow_reach_b F1 T1 B f id = true -> flow_reach F1 T1 f id = true.
Proof.
  unfold flow_reach_b, flow_reach. intros H.
  apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    [ left; exact H | right ].
  apply existsb_exists in H as ([x a] & Hin & Hp).
  apply existsb_exists. exists (x, a). split; [ exact Hin | ].
  apply andb_true_iff in Hp as [Hx Ha].
  apply andb_true_iff. split; [ exact Hx | ].
  exact (alloc_has_code_b_le F1 B a id Ha).
Qed.

Lemma flow_reach2_b_le (F1 : facts) (T1 : tables) (B : list code_id)
    (b : bool) (f : variable) (id : code_id) :
  flow_reach2_b F1 T1 B b f id = true -> flow_reach2 F1 T1 b f id = true.
Proof.
  destruct b; cbn [flow_reach2_b flow_reach2];
    [ exact (flow_reach_b_le F1 T1 B f id) | ].
  unfold flow_reach_ub, flow_reach_u. intros H.
  apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    [ left; exact (flow_reach_b_le F1 T1 B f id H) | right; exact H ].
Qed.

(* [flow_reach2_b] off renamed facts and tables, as
   FlambdaReaperUnboxingRefinesWithin2Proofs.flow_reach2_ren. *)
Section ReachB.

Variable r : list (node * node).
Local Abbreviation rn := (renamed r).

Variables F1 F : facts.
Variables T1 T : tables.
Variable B : list code_id.
Hypothesis Hcons : ∀ a f b,
  is_real_field f = false -> (a, f, b) ∈ f_constructor F1 ->
  (rn a, f, rn b) ∈ f_constructor F.
Hypothesis Hanys : ∀ a, a ∈ f_any_source F1 -> rn a ∈ f_any_source F.
Hypothesis Hcid : ∀ id, rn (Node_code_id id) = Node_code_id id.
Hypothesis Tas : ∀ a, a ∈ t_any_source T1 -> rn a ∈ t_any_source T.
Hypothesis Tso : ∀ a b,
  (a, b) ∈ t_sources T1 -> (rn a, rn b) ∈ t_sources T.

Lemma alloc_has_code_b_ren (a : node) (id : code_id) :
  alloc_has_code_b F1 B a id = true -> alloc_has_code_b F B (rn a) id = true.
Proof.
  unfold alloc_has_code_b. intros H.
  apply existsb_exists in H as ([[b rel] w] & Hin & Hp).
  apply andb_true_iff in Hp as [Hp Hw]. apply andb_true_iff in Hp as [Hb Hr].
  apply node_eqb_eq in Hb. apply field_eqb_eq in Hr. subst b rel.
  apply existsb_exists.
  exists (rn a, Field_call_witness Known_arity_code_pointer, rn w).
  split;
    [ exact (Hcons a (Field_call_witness Known_arity_code_pointer) w eq_refl
               Hin)
    | ].
  apply andb_true_iff. split.
  { rewrite node_eqb_refl, field_eqb_refl. reflexivity. }
  apply orb_true_iff in Hw as [Hw | Hw]; apply orb_true_iff.
  - left. apply andb_true_iff in Hw as [Hb Hw].
    apply andb_true_iff. split; [ exact Hb | ].
    apply mem_node_In. apply Hanys. apply mem_node_In. exact Hw.
  - right. exact (W2P.code_of_witness_ren r F1 F Hcons Hcid w id Hw).
Qed.

Lemma flow_reach_b_ren (f : variable) (id : code_id) :
  rn (Node_variable f) = Node_variable f ->
  flow_reach_b F1 T1 B f id = true -> flow_reach_b F T B f id = true.
Proof.
  unfold flow_reach_b. intros Hf H. rewrite <- Hf.
  apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    [ left; exact (W2P.any_source_ren r T1 T Tas _ H) | right ].
  exact (W2P.sources_ren r T1 T Tso _ _ _
           (fun a => alloc_has_code_b_ren a id) H).
Qed.

Lemma flow_reach2_b_ren (b : bool) (f : variable) (id : code_id) :
  rn (Node_variable f) = Node_variable f ->
  flow_reach2_b F1 T1 B b f id = true -> flow_reach2_b F T B b f id = true.
Proof.
  intros Hf.
  destruct b; cbn [flow_reach2_b]; [ exact (flow_reach_b_ren f id Hf) | ].
  unfold flow_reach_ub. intros H.
  apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    [ left; exact (flow_reach_b_ren f id Hf H) | right ].
  rewrite <- Hf.
  exact (W2P.sources_ren r T1 T Tso _ _ _
           (fun a => W2P.alloc_unknown_code_ren r F1 F Hcons Hcid a id) H).
Qed.

End ReachB.

(* From the unit's tables with poison to its tables, at a node with a use,
   as FlambdaReaperUnboxingRefinesWithin3Proofs.flow_reach2_used. *)
Lemma flow_reach_b_used (F : facts) (T : tables) (B : list code_id)
    (f : variable) (id : code_id) :
  mem_node (Node_variable f) (t_has_usage T) = true ->
  flow_reach_b F (poisoned_tables F T) B f id = true ->
  flow_reach_b F T B f id = true.
Proof.
  unfold flow_reach_b. intros Hu H.
  apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    [ left; exact (W3P.any_source_used F T _ Hu H) | right; exact H ].
Qed.

Lemma flow_reach2_b_used (F : facts) (T : tables) (B : list code_id)
    (b : bool) (f : variable) (id : code_id) :
  mem_node (Node_variable f) (t_has_usage T) = true ->
  flow_reach2_b F (poisoned_tables F T) B b f id = true ->
  flow_reach2_b F T B b f id = true.
Proof.
  intros Hu. destruct b; cbn [flow_reach2_b];
    [ exact (flow_reach_b_used F T B f id Hu) | ].
  unfold flow_reach_ub. intros H.
  apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    [ left; exact (flow_reach_b_used F T B f id Hu H) | right; exact H ].
Qed.

(* [read_used_reach_covered] of
   FlambdaReaperUnboxingRefinesWithin9Proofs.v for [flow_reach2_b]. *)
Lemma read_reach_b_covered (is_local : field -> bool)
    (r : list (node * node)) (F1 F : facts) (T : tables) (B : list code_id)
    (e : expr) :
  renaming_ok r e = true ->
  analysis_within_read is_local r F1 F T = true ->
  ∀ (b : bool) (f : variable) (id : code_id),
    f ∈ variables_of e ->
    is_var_used (solution_of_tables T) f Value = true ->
    flow_reach2_b F1
      (pull_tables r (read_tables is_local F T (rename_facts r F1))) B b f
      id
    = true ->
    flow_reach2_b F T B b f id = true.
Proof.
  intros Hok Hw b f id Hf' Hu H.
  unfold analysis_within_read in Hw. apply andb_true_iff in Hw as [_ Hf].
  pose proof (W3P.facts_poison_graph is_local r F1 F T Hf) as Hg.
  destruct Hg as (_ & _ & _ & Hc & _ & _ & _ & _ & _ & Has & _).
  cbn [graph_of_facts W3P.poison_graph g_constructor g_any_source] in Hc, Has.
  assert (Hc' : ∀ a g c, is_real_field g = false ->
                (a, g, c) ∈ f_constructor F1 ->
                (renamed r a, g, renamed r c) ∈ f_constructor F).
  { intros a g c Hg' Hin. destruct (Hc a g c Hin) as [H' | H'];
      [ exact H' | ].
    unfold poison_constructor_ok in H'. rewrite Hg' in H'.
    rewrite !andb_false_r, andb_false_l in H'. discriminate H'. }
  set (T' := poisoned_tables F T).
  assert (Tas : ∀ a, a ∈ t_any_source (pull_tables r T') ->
                     renamed r a ∈ t_any_source T')
    by (intros a; apply W2P.in_pull_node).
  assert (Tso : ∀ a c, (a, c) ∈ t_sources (pull_tables r T') ->
                       (renamed r a, renamed r c) ∈ t_sources T')
    by (intros a c; apply W2P.in_pull_pair).
  pose proof (fun id => W2P.renamed_code_id r e id Hok) as Hcid.
  apply (flow_reach2_b_used F T B b f id Hu).
  change (flow_reach2_b F1 (pull_tables r T') B b f id = true) in H.
  exact (flow_reach2_b_ren r F1 F _ T' B Hc' Has Hcid Tas Tso b f id
           (W2P.renamed_variable r e f Hok Hf') H).
Qed.

(* [positions_used_reach_covered] of
   FlambdaReaperUnboxingRefinesWithin14Proofs.v for [flow_reach2_b]: the
   flow reads no position. *)
Lemma positions_reach_b_covered (is_local : field -> bool)
    (r : list (node * node)) (pm : position_map) (F1 F : facts)
    (T : tables) (B : list code_id) (e : expr) :
  renaming_ok r e = true ->
  analysis_within_pos is_local r pm F1 F T = true ->
  ∀ (b : bool) (f : variable) (id : code_id),
    f ∈ variables_of e ->
    is_var_used (solution_of_tables T) f Value = true ->
    id ∈ map fst (bound_code_metadata e) ->
    flow_reach2_b F1
      (pull_tables r
         (read_tables is_local F T (rename_facts r (move_positions pm F1))))
      B b f id
    = true ->
    flow_reach2_b F T B b f id = true.
Proof.
  intros Hok Hw b f id Hf Hu _ H.
  unfold analysis_within_pos in Hw. apply andb_true_iff in Hw as [Hw _].
  exact (read_reach_b_covered is_local r (move_positions pm F1) F T B e Hok
           Hw b f id Hf Hu H).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem unit_flow3_ret_in_bound : unit_flow3_ret_in_bound_statement.
Proof.
  intros nr u F T cannot_change code_deps dominated to_unbox B e H.
  unfold calls_unboxing_unit_flow3_ret_nr in H.
  unfold calls_unboxing_unit_flow3_ret_b_nr. cbv zeta in H |- *.
  apply andb_true_iff in H as [H Hret].
  apply andb_true_iff in H as [H Huses].
  rewrite Huses, Hret, !andb_true_r.
  exact (proj1 (calls_mono_f3 F (solution_of_tables T)
                  (fun n => mem_node n cannot_change) code_deps
                  (static_names code_ids_bound e) (bound_code_metadata e)
                  (fst (unit_unboxed_fields F T dominated to_unbox e)) nr
                  (flow_reach2 F T) (flow_reach2_b F T B) (over_reach F T)
                  (over_reach F T) (rem_reach F T) (rem_reach F T)
                  (variables_of e)
                  (fun b f id _ _ _ => flow_reach2_b_le F T B b f id)
                  (fun _ _ H' => H') (fun _ _ H' => H'))
           e _ _ (incl_refl _) H).
Qed.

Theorem unit_never_ret_in_bound : unit_never_ret_in_bound_statement.
Proof.
  intros nr u F T cannot_change code_deps dominated to_unbox B e H.
  unfold calls_unboxing_unit_never_ret_nr in H.
  unfold calls_unboxing_unit_never_ret_b_nr. cbv zeta in H |- *.
  apply andb_true_iff in H as [H Hret].
  apply andb_true_iff in H as [H Huses].
  rewrite Huses, Hret, !andb_true_r.
  exact (proj1 (calls_mono_n F (solution_of_tables T)
                  (fun n => mem_node n cannot_change) code_deps
                  (static_names code_ids_bound e) (bound_code_metadata e)
                  (fst (unit_unboxed_fields F T dominated to_unbox e)) nr
                  (flow_reach2 F T) (flow_reach2_b F T B) (over_reach F T)
                  (over_reach F T) (rem_reach F T) (rem_reach F T)
                  (variables_of e)
                  (fun b f id _ _ _ => flow_reach2_b_le F T B b f id)
                  (fun _ _ H' => H') (fun _ _ H' => H'))
           e _ _ (incl_refl _) H).
Qed.

(* The statements of the class from the facts of the first rebuilt unit,
   moved, within the unit's ([analysis_within_pos]), whatever the
   tables. *)
Lemma bound_flow3_of_pos (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (pdc : bool) (nr : code_id -> bool)
    (r : list (node * node)) (slots : slot_kinds) :
  is_local_slots_only is_local ->
  (∀ f : field, is_local f = false) ∨ projection_free e = true ->
  in_flow_fragment e = true ->
  any_kind_arguments e = true ->
  results_kinded [] [] e = true ->
  well_formed_unit u e = true ->
  exits_one_value u e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  check_field_used_exact is_local (traverse_unit flag u e) T = true ->
  check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
  FlambdaReaperCallingConventionsSpec.check_apply_widgets
    (traverse_unit flag u e) T
  = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  renaming_ok r e = true ->
  analysis_within_pos is_local r
    (cc_position_map flag u e T cannot_change pdc r)
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
    (traverse_unit flag u e) T
  = true ->
  calls_unboxing_unit_flow3_ret_b_nr nr u (traverse_unit flag u e) T
    cannot_change (unit_code_deps flag u e) dominated to_unbox
    (first_bound flag u e T cannot_change pdc) e
  = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
  program_refines_observably e
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1
    Hok Hpos Hcalls Hcheck Hwk.
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                is_local u e T Hslots Hproj) as Hlrs.
  destruct (W14P.positions_closed is_local r _ _ _ T Hpos Hclosed Hlrs)
    as [Hc1 Hlr1].
  destruct (covered_parts _ _ _ _ e
              (W14P.positions_used_reach_covered is_local r _ _ _ T e Hok
                 Hpos))
    as (_ & Ho & Hm).
  unfold calls_unboxing_unit_flow3_ret_b_nr in Hcalls. cbv zeta in Hcalls.
  apply andb_true_iff in Hcalls as [Hcalls Hret].
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  exact (W17P.ret_tables_flow3_wk_g flag is_local u e T _ cannot_change
           dominated to_unbox pdc nr slots _ _ Hslots Hfrag Hclosed Hfrag1
           Hc1 Hlr1 Hcalls Huses Hret
           (positions_reach_b_covered is_local r _ _ _ T _ e Hok Hpos) Ho Hm
           (first_flow2_b_ok flag is_local u _ _ Hslots Hfrag1 Hc1 Hlr1)
           Hcheck (W17P.well_formed_code_closed u e Hwf)
           (CCP.rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           Hwk).
Qed.

Lemma bound_never_of_pos (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (pdc : bool) (nr : code_id -> bool)
    (r : list (node * node)) (slots : slot_kinds) :
  is_local_slots_only is_local ->
  (∀ f : field, is_local f = false) ∨ projection_free e = true ->
  in_flow_fragment e = true ->
  any_kind_arguments e = true ->
  results_kinded [] [] e = true ->
  well_formed_unit u e = true ->
  exits_one_value u e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  check_field_used_exact is_local (traverse_unit flag u e) T = true ->
  check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
  FlambdaReaperCallingConventionsSpec.check_apply_widgets
    (traverse_unit flag u e) T
  = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  renaming_ok r e = true ->
  analysis_within_pos is_local r
    (cc_position_map flag u e T cannot_change pdc r)
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
    (traverse_unit flag u e) T
  = true ->
  calls_unboxing_unit_never_ret_b_nr nr u (traverse_unit flag u e) T
    cannot_change (unit_code_deps flag u e) dominated to_unbox
    (first_bound flag u e T cannot_change pdc) e
  = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
  program_refines_observably e
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1
    Hok Hpos Hcalls Hcheck Hwk.
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                is_local u e T Hslots Hproj) as Hlrs.
  destruct (W14P.positions_closed is_local r _ _ _ T Hpos Hclosed Hlrs)
    as [Hc1 Hlr1].
  destruct (covered_parts _ _ _ _ e
              (W14P.positions_used_reach_covered is_local r _ _ _ T e Hok
                 Hpos))
    as (_ & Ho & Hm).
  unfold calls_unboxing_unit_never_ret_b_nr in Hcalls. cbv zeta in Hcalls.
  apply andb_true_iff in Hcalls as [Hcalls Hret].
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  exact (W17P.ret_tables_never_wk_g flag is_local u e T _ cannot_change
           dominated to_unbox pdc nr slots _ _ Hslots Hfrag Hclosed Hfrag1
           Hc1 Hlr1 Hcalls Huses Hret
           (positions_reach_b_covered is_local r _ _ _ T _ e Hok Hpos) Ho Hm
           (first_flow2_b_ok flag is_local u _ _ Hslots Hfrag1 Hc1 Hlr1)
           Hcheck (W17P.well_formed_code_closed u e Hwf)
           (CCP.rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           Hwk).
Qed.

Theorem bound_positions_flow3_ret_wk_observably :
  bound_positions_flow3_ret_wk_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck Hwk.
  exact (bound_flow3_of_pos flag is_local u e T cannot_change dominated
           to_unbox pdc nr r slots Hslots Hproj Hfrag Hany Hrk Hwf Hone
           Hclosed Hexact Hccc Hwid Hfrag1 Hok
           (W15P.cc_positions_within flag is_local u e T cannot_change pdc r
              HL Ha Hp Hw)
           Hcalls Hcheck Hwk).
Qed.

Theorem bound_positions_auto_ret_wk_observably :
  bound_positions_auto_ret_wk_observably_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox pdc nr r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Hw Hcalls Hcheck Hwk.
  exact (bound_positions_flow3_ret_wk_observably Auto is_local u e T
           cannot_change dominated to_unbox pdc nr r slots Hslots Hproj Hfrag
           Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok HL
           (W15P.traverse_arguments_called (fun _ => false) u e T (proj1 HL))
           (W15P.traverse_parameters_sourced Auto (fun _ => false) u e T
              (proj1 HL))
           Hw Hcalls Hcheck Hwk).
Qed.

Theorem bound_positions_never_ret_wk_observably :
  bound_positions_never_ret_wk_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck Hwk.
  exact (bound_never_of_pos flag is_local u e T cannot_change dominated
           to_unbox pdc _ r slots Hslots Hproj Hfrag Hany Hrk Hwf Hone
           Hclosed Hexact Hccc Hwid Hfrag1 Hok
           (W15P.cc_positions_within flag is_local u e T cannot_change pdc r
              HL Ha Hp Hw)
           Hcalls Hcheck Hwk).
Qed.

Theorem sched_bound_positions_flow3_ret_wk_observably :
  sched_bound_positions_flow3_ret_wk_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HS Ha Hp Hw Hcalls Hcheck Hwk.
  exact (bound_flow3_of_pos flag is_local u e T cannot_change dominated
           to_unbox pdc nr r slots Hslots Hproj Hfrag Hany Hrk Hwf Hone
           Hclosed Hexact Hccc Hwid Hfrag1 Hok
           (W18P.sched_cc_positions_within flag is_local u e T cannot_change
              pdc r HS Ha Hp Hw)
           Hcalls Hcheck Hwk).
Qed.

Theorem sched_bound_positions_auto_ret_wk_observably :
  sched_bound_positions_auto_ret_wk_observably_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox pdc nr r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HS Hw Hcalls Hcheck Hwk.
  exact (sched_bound_positions_flow3_ret_wk_observably Auto is_local u e T
           cannot_change dominated to_unbox pdc nr r slots Hslots Hproj Hfrag
           Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok HS
           (W15P.traverse_arguments_called (fun _ => false) u e T (proj2 HS))
           (W15P.traverse_parameters_sourced Auto (fun _ => false) u e T
              (proj2 HS))
           Hw Hcalls Hcheck Hwk).
Qed.

Theorem sched_bound_positions_never_ret_wk_observably :
  sched_bound_positions_never_ret_wk_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HS Ha Hp Hw Hcalls Hcheck Hwk.
  exact (bound_never_of_pos flag is_local u e T cannot_change dominated
           to_unbox pdc _ r slots Hslots Hproj Hfrag Hany Hrk Hwf Hone
           Hclosed Hexact Hccc Hwid Hfrag1 Hok
           (W18P.sched_cc_positions_within flag is_local u e T cannot_change
              pdc r HS Ha Hp Hw)
           Hcalls Hcheck Hwk).
Qed.

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

Local Open Scope positive_scope.

Lemma no_local_slots : is_local_slots_only X.no_local.
Proof. intros f H. discriminate H. Qed.

(* The premises of [sched_bound_positions_auto_ret_wk_observably_statement]
   that are tests, then the parts of the statement that are, on the unit
   with the call kind [ck]. *)
Definition cx_parts (ck : call_kind) : list bool :=
  let e := ChangedExternalExample.unit_expr ck in
  let F := traverse_unit Auto X.interface e in
  let T := ChangedExternalExample.tables ck in
  let cc := ChangedExternalExample.cannot_change ck in
  let B := first_bound Auto X.interface e T cc true in
  let r := ChangedExternalBound.shift in
  [in_flow_fragment e; any_kind_arguments e; results_kinded [] [] e;
   well_formed_unit X.interface e; exits_one_value X.interface e;
   check_closed X.no_local F T; check_field_used_exact X.no_local F T;
   check_cc_closed F T cc;
   FlambdaReaperCallingConventionsSpec.check_apply_widgets F T;
   in_heap_fragment (first_rebuild Auto X.interface e T cc true);
   renaming_ok r e;
   analysis_within_read X.no_local r
     (move_positions (cc_position_map Auto X.interface e T cc true r)
        (traverse_unit Auto X.interface
           (first_rebuild Auto X.interface e T cc true)))
     F T;
   calls_unboxing_unit_flow3_ret_b_nr (fun _ => false) X.interface F T cc
     (unit_code_deps Auto X.interface e) [] [] B e;
   check_unboxed_reads F T [] [];
   well_kinded_unit [] (unit_return X.interface) (unit_exn X.interface) e;
   ChangedExternalExample.code20_changes ck;
   negb (alloc_has_code_b F B (Node_variable 63) 20);
   negb (flow_reach2_b F T B true 63 20);
   negb (flow_reach2_b F T B false 63 20)].

Lemma cx_parts_ok :
  forallb (fun ck => forallb (fun b => b) (cx_parts ck))
    ExternalCallExample.calls
  = true.
Proof. vm_cast_no_check (eq_refl true). Qed.

Lemma cx_tables_eq (ck : call_kind) :
  ChangedExternalExample.tables ck
  = inflate X.no_local
      (traverse_unit Auto X.interface (ChangedExternalExample.unit_expr ck))
      200 empty_tables.
Proof.
  unfold ChangedExternalExample.tables, ChangedExternalExample.facts.
  reflexivity.
Qed.

Lemma split19 (b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11 b12 b13 b14 b15 b16 b17
    b18 b19 : bool) :
  forallb (fun b => b)
    [b1; b2; b3; b4; b5; b6; b7; b8; b9; b10; b11; b12; b13; b14; b15; b16;
     b17; b18; b19]
  = true ->
  b1 = true ∧ b2 = true ∧ b3 = true ∧ b4 = true ∧ b5 = true ∧ b6 = true
  ∧ b7 = true ∧ b8 = true ∧ b9 = true ∧ b10 = true ∧ b11 = true
  ∧ b12 = true ∧ b13 = true ∧ b14 = true ∧ b15 = true ∧ b16 = true
  ∧ b17 = true ∧ b18 = true ∧ b19 = true.
Proof.
  cbn [forallb]. rewrite andb_true_r. intros H.
  repeat (let H1 := fresh "H" in apply andb_true_iff in H as [H1 H]).
  repeat split; assumption.
Qed.

Theorem changed_external_bound : changed_external_bound_statement.
Proof.
  intros ck Hck. cbv zeta.
  assert (HB : first_bound Auto X.interface
                 (ChangedExternalExample.unit_expr ck)
                 (ChangedExternalExample.tables ck)
                 (ChangedExternalExample.cannot_change ck) true
               = [20]).
  { destruct Hck as [<- | [<- | [<- | [<- | []]]]];
      vm_compute; reflexivity. }
  pose proof (proj1 (forallb_forall _ _) cx_parts_ok ck Hck) as H.
  cbv beta in H. unfold cx_parts in H. cbv zeta in H.
  destruct (split19 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ H)
    as (H1 & H2 & H3 & H4 & H5 & H6 & H7 & H8 & H9 & H10 & H11 & H12 & H13
        & H14 & H15 & H16 & H17 & H18 & H19).
  apply negb_true_iff in H17, H18, H19.
  assert (HS : schedule_solution X.no_local
                 (traverse_unit Auto X.interface
                    (ChangedExternalExample.unit_expr ck))
                 (ChangedExternalExample.tables ck)).
  { rewrite cx_tables_eq. apply SP.inflate_schedule.
    rewrite <- cx_tables_eq. exact H6. }
  refine (conj HB (conj H16 (conj H17 (conj H18 (conj H19 (conj H13 _)))))).
  exact (sched_bound_positions_auto_ret_wk_observably X.no_local X.interface
           (ChangedExternalExample.unit_expr ck)
           (ChangedExternalExample.tables ck)
           (ChangedExternalExample.cannot_change ck) [] [] true
           (fun _ => false) ChangedExternalBound.shift [] no_local_slots
           (or_introl (fun _ => eq_refl)) H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11
           HS H12 H13 H14 H15).
Qed.

(* The parts of [escaping_code_bound_statement] that are tests. *)
Definition esc_parts : list bool :=
  let F := EscapeExample.facts in
  let T := EscapeExample.tables in
  let cc := derive_cannot_change F T in
  [check_closed X.no_local F T;
   forallb (fun w => negb (mem_node w (f_any_source F)))
     (EscapeExample.known_witnesses (Node_variable 13));
   existsb (fun w => mem_node w (f_any_source F))
     (EscapeExample.known_witnesses (Node_variable 63));
   mem_node (Node_variable 22) (t_any_source T);
   flow_reach2_b F T (EscapeExample.bound cc) true 22 20;
   Bool.eqb (EscapeExample.new_check cc) (EscapeExample.old_check cc);
   negb (EscapeExample.new_check []);
   negb (EscapeExample.old_check [])].

Lemma esc_parts_ok : forallb (fun b => b) esc_parts = true.
Proof. vm_cast_no_check (eq_refl true). Qed.

Lemma split8 (b1 b2 b3 b4 b5 b6 b7 b8 : bool) :
  forallb (fun b => b) [b1; b2; b3; b4; b5; b6; b7; b8] = true ->
  b1 = true ∧ b2 = true ∧ b3 = true ∧ b4 = true ∧ b5 = true ∧ b6 = true
  ∧ b7 = true ∧ b8 = true.
Proof.
  cbn [forallb]. rewrite andb_true_r. intros H.
  repeat (let H1 := fresh "H" in apply andb_true_iff in H as [H1 H]).
  repeat split; assumption.
Qed.

Lemma esc_tables_eq :
  EscapeExample.tables
  = inflate X.no_local EscapeExample.facts 200 empty_tables.
Proof. unfold EscapeExample.tables. reflexivity. Qed.

Theorem escaping_code_bound : escaping_code_bound_statement.
Proof.
  unfold escaping_code_bound_statement. cbv zeta.
  pose proof esc_parts_ok as H. unfold esc_parts in H. cbv zeta in H.
  destruct (split8 _ _ _ _ _ _ _ _ H)
    as (H1 & H2 & H3 & H4 & H5 & H6 & H7 & H8).
  apply Bool.eqb_prop in H6.
  apply negb_true_iff in H7, H8.
  assert (HS : schedule_solution X.no_local EscapeExample.facts
                 EscapeExample.tables).
  { rewrite esc_tables_eq. apply SP.inflate_schedule.
    rewrite <- esc_tables_eq. exact H1. }
  assert (HB1 : EscapeExample.bound
                  (derive_cannot_change EscapeExample.facts
                     EscapeExample.tables)
                = [20])
    by (vm_compute; reflexivity).
  assert (HB2 : EscapeExample.bound [] = [20]) by (vm_compute; reflexivity).
  exact (conj HS (conj HB1 (conj HB2 (conj H2 (conj H3 (conj H4 (conj H5
           (conj H6 (conj H7 H8))))))))).
Qed.
