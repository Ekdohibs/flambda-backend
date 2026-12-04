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

(* The steps of the relation of the two runs
   (FlambdaReaperUnboxingRefinesWithin10PoisProofs.v) for the witness of
   known arity of code whose parameters a mask keeps, and for a call of
   known arity of such code, with the facts of the first run moved by a
   position map ([facts_moved] of
   FlambdaReaperUnboxingRefinesWithin20FrameSpec.v). Nothing here needs
   review.

   The relation is [sim] of the first run's accumulator with its facts
   moved: every fact of the first run, moved and renamed, is one of the
   unit up to poison. The steps are those of
   FlambdaReaperUnboxingRefinesWithin15SimProofs.v ([step_known_witness_le],
   [step_known_widget_le]) with the parameters (the arguments) of the
   first rebuilt unit those that the mask keeps of the unit's, renamed (up
   to poison), rather than the first ones, and with the map of the
   witness made the kept positions: a parameter (an argument) at position
   [i] in the first run is the [i]-th kept, at the position that the map
   moves [i] to in the unit ([kept_indexed], [kept_indexed_any], from
   FlambdaReaperUnboxingRefinesWithin20KeptProofs.kept_positions_nth').
   Moving the facts of the accumulator commutes with the operations that
   add no argument or parameter fact ([facts_moved_fresh],
   [facts_moved_note_simples], [facts_moved_cond_alias]) and maps the
   facts that [add_facts] adds ([facts_moved_add]). The nodes of the
   parameters are made by [fresh_list] in both runs, one for each
   parameter in the unit, one for each kept parameter in the first
   rebuilt unit: the relation renames the first run's to those that the
   mask keeps, the unit's other nodes made alone
   ([step_fresh_list_mask]).

   The preparation of the code ([step_prepare_code_mask], the route of
   [step_prepare_code_le]): the results, the exception and [my_closure]
   alike, the parameters by the mask, the witness of known arity by the
   kept positions, and the witnesses of unknown arity as for the last
   parameters deleted ([step_non_tupled_witnesses_mask], which reads of
   the parameters only that they are made before): the first rebuild
   keeps the group of a deleted parameter as an empty one, so each group
   of the first rebuilt unit is the first nodes (none, or all) of the
   group of the unit at its place. The map leaves the positions of the
   witnesses of unknown arity, so moving the facts commutes with their
   creation ([facts_moved_unknown]: the parameter facts they add are of
   the witnesses that [fresh_list] makes, [witness_deps_facts],
   [fresh_list_range]). The code dep of the first rebuilt unit, renamed,
   is that of the unit with the parameters that the mask keeps
   ([cd_mask]).

   The call of such code ([step_call_kind_mask], the route of
   [step_call_kind_le]): the widget of the call as above, then the
   accessor of the closure and the apply dep, whose facts no map moves
   ([facts_moved_add_fact], [facts_moved_add_apply]).

   The code that the first rebuild gives ([step_prepare_code_mask_rebuilt],
   as [step_prepare_code_rebuilt] for the last parameters): for code whose
   parameters each have one component and whose decisions keep its
   results, the first rebuild keeps the parameters that the decisions
   keep ([filter_kept] of [map is_kept]), each group of the new arity is
   that of a parameter, of one component or none ([mask_sizes]), so the
   premises of [step_prepare_code_mask] hold with the mask of the
   decisions ([groups_prefix_mask], [group_by_sizes_ones]).

   The aliases of the parameters of the body of such code
   ([step_code_params_mask], as [step_code_params_le]): those of the
   kept parameters, renamed, are among those of the unit
   ([combine_filter_kept]); no map moves an alias.

   A call of such code with its continuations ([step_apply_mask], as
   [step_apply_le]): the parameters of the continuations and the
   exception argument as there, run on the accumulator with its facts
   moved (the facts they add are of any usage or aliases, which no map
   moves: [facts_moved_find_cont]), then [step_call_kind_mask], with the
   map of the witness of the call ([apply_witness_node]) the kept
   positions. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs
  FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin15SimProofs
  FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin20FrameSpec
  FlambdaReaperUnboxingRefinesWithin20KeptSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesWithin20KeptProofs
  FlambdaReaperUnboxingRefinesWithin20FrameProofs.
Import ListNotations.

Module FP.
  Import FlambdaReaperUnboxingRefinesWithin20FrameProofs.
  Abbreviation create_unknown_arity_call_witnesses_frame :=
    create_unknown_arity_call_witnesses_frame (only parsing).
  Abbreviation fresh_list_frame := fresh_list_frame (only parsing).
  Abbreviation frame_moved := frame_moved (only parsing).
  Abbreviation more_facts_cleared := more_facts_cleared (only parsing).
End FP.
Module KP.
  Import FlambdaReaperUnboxingRefinesWithin20KeptProofs.
  Abbreviation kept_positions_nth' := kept_positions_nth' (only parsing).
  Abbreviation moved_kept := moved_kept (only parsing).
  Abbreviation indexed_nth_iff := indexed_nth_iff (only parsing).
End KP.

Lemma facts_moved_add (pm : position_map) (L : list fact) (a : acc) :
  facts_moved pm (add_facts L a)
  = add_facts (map (moved_fact pm) L) (facts_moved pm a).
Proof. unfold facts_moved, add_facts. cbn. rewrite map_app. reflexivity.
Qed.

Lemma facts_moved_fresh (pm : position_map) (a : acc) :
  fresh (facts_moved pm a) = (fst (fresh a), facts_moved pm (snd (fresh a))).
Proof. reflexivity. Qed.

Lemma fact_nodes_moved (pm : position_map) (g : fact) :
  fact_nodes (moved_fact pm g) = fact_nodes g.
Proof. destruct g; reflexivity. Qed.

(* The [i]-th node of [ps1], renamed, is the [i]-th that [mask] keeps of
   [ps], at the position that the kept positions give [i]. *)
Lemma kept_indexed (r : list (node * node)) (mask : list bool)
    (ps1 ps : list node) (i : nat) (p1 : node) :
  length mask = length ps -> map (renamed r) ps1 = filter_kept mask ps ->
  (i, p1) ∈ indexed ps1 ->
  ∃ m : nat,
    find (fun p => Nat.eqb (fst p) i) (kept_positions mask) = Some (i, m)
    ∧ (m, renamed r p1) ∈ indexed ps.
Proof.
  intros Hlen Hps Hin.
  apply KP.indexed_nth_iff in Hin.
  pose proof (map_nth_error (renamed r) i ps1 Hin) as H.
  rewrite Hps in H.
  destruct (KP.kept_positions_nth' mask ps i _ Hlen H) as (m & Hf & Hm).
  exists m. split; [ exact Hf | apply KP.indexed_nth_iff; exact Hm ].
Qed.

(* The same for any list: the [i]-th element that [mask] keeps of [l] is
   at the position that the kept positions give [i]. *)
Lemma kept_indexed_any {A : Type} (mask : list bool) (l : list A)
    (i : nat) (y : A) :
  length mask = length l -> (i, y) ∈ indexed (filter_kept mask l) ->
  ∃ m : nat,
    find (fun p => Nat.eqb (fst p) i) (kept_positions mask) = Some (i, m)
    ∧ (m, y) ∈ indexed l.
Proof.
  intros Hlen Hin. apply KP.indexed_nth_iff in Hin.
  destruct (KP.kept_positions_nth' mask l i y Hlen Hin) as (m & Hf & Hm).
  exists m. split; [ exact Hf | apply KP.indexed_nth_iff; exact Hm ].
Qed.

Lemma filter_kept_in {A : Type} (mask : list bool) (l : list A) (x : A) :
  x ∈ filter_kept mask l -> x ∈ l.
Proof.
  revert mask. induction l as [ | y l IH]; intros mask Hx; [ exact Hx | ].
  destruct mask as [ | keep mask]; cbn [filter_kept] in Hx.
  - destruct Hx as [<- | Hx]; [ left; reflexivity | right ].
    exact (IH [] Hx).
  - destruct keep; [ destruct Hx as [<- | Hx]; [ left; reflexivity | ] | ];
      right; exact (IH mask Hx).
Qed.

Lemma simple_symbols_filter_kept (mask : list bool) (l : list simple) :
  incl (simple_symbols (filter_kept mask l)) (simple_symbols l).
Proof.
  intros x Hx. unfold simple_symbols in *.
  apply in_flat_map in Hx as (s & Hs & Hx). apply in_flat_map.
  exists s. split; [ exact (filter_kept_in mask l s Hs) | exact Hx ].
Qed.

Lemma facts_moved_note_simples (pm : position_map) (l : list simple)
    (a : acc) :
  facts_moved pm (note_simples l a) = note_simples l (facts_moved pm a).
Proof.
  unfold note_simples. revert a.
  induction l as [ | s l IH]; intros a; [ reflexivity | ].
  cbn [List.fold_left]. rewrite IH. f_equal. destruct s; reflexivity.
Qed.

Lemma facts_moved_cond_alias (pm : position_map) (env : traverse_env)
    (x y : node) (a : acc) :
  facts_moved pm (cond_alias env x y a) = cond_alias env x y (facts_moved pm a).
Proof.
  unfold cond_alias. destruct (env_current_code_id env); reflexivity.
Qed.


(* ======================================================================== *)
(* The preparation of the code                                              *)
(* ======================================================================== *)

Lemma facts_moved_fresh_list (pm : position_map) (n : nat) (a : acc) :
  fresh_list n (facts_moved pm a)
  = (fst (fresh_list n a), facts_moved pm (snd (fresh_list n a))).
Proof.
  revert a. induction n as [ | n IH]; intros a; [ reflexivity | ].
  cbn [fresh_list]. rewrite facts_moved_fresh.
  destruct (fresh a) as [v b]. cbn [fst snd]. rewrite IH.
  destruct (fresh_list n b) as [vs c]. reflexivity.
Qed.

Lemma fresh_list_facts (n : nat) (a : acc) :
  acc_facts (snd (fresh_list n a)) = acc_facts a.
Proof.
  revert a. induction n as [ | n IH]; intros a; [ reflexivity | ].
  cbn [fresh_list]. destruct (fresh a) as [v b] eqn:F.
  specialize (IH b). destruct (fresh_list n b) as [vs c]. cbn [snd] in *.
  rewrite IH. unfold fresh in F. injection F as _ <-. reflexivity.
Qed.

(* The nodes that [fresh_list] makes are made from the counter on. *)
Lemma fresh_list_range (n : nat) (a : acc) (w : node) :
  w ∈ fst (fresh_list n a) ->
  ∃ k : positive,
    w = Node_made k ∧ (acc_next a <= k)%positive
    ∧ (k < acc_next (snd (fresh_list n a)))%positive.
Proof.
  revert a. induction n as [ | n IH]; intros a Hw; [ destruct Hw | ].
  cbn [fresh_list] in Hw |- *.
  destruct (fresh a) as [v b] eqn:F.
  destruct (fresh_list n b) as [vs c] eqn:E. cbn [fst snd] in Hw |- *.
  unfold fresh in F. injection F as Hv Hb. subst v.
  pose proof (grows_fresh_list n b) as G. rewrite E in G.
  destruct G as (_ & _ & _ & _ & _ & Gk). cbn [snd] in Gk.
  rewrite <- Hb in Gk. cbn [acc_next] in Gk.
  destruct Hw as [<- | Hw].
  - exists (acc_next a). split; [ reflexivity | split; lia ].
  - destruct (IH b ltac:(rewrite E; exact Hw)) as (k & -> & H1 & H2).
    rewrite E in H2.
    cbn [snd] in H2. rewrite <- Hb in H1. cbn [acc_next] in H1.
    exists k. split; [ reflexivity | split; lia ].
Qed.

(* A fact that the position maps leave as they are. *)
Definition unmoved (g : fact) : Prop :=
  ∀ pm : position_map, moved_fact pm g = g.

(* The facts that [unknown_arity_witness_deps] adds: parameter facts of
   its witnesses, and facts that no map moves. *)
Lemma witness_deps_facts (id : code_id) (rs : list node) (x : node) :
  ∀ (pw : list (list node * node)) (a : acc) (g : fact),
    g ∈ acc_facts (unknown_arity_witness_deps id rs x pw a) ->
    g ∈ acc_facts a ∨ unmoved g
    ∨ ∃ (w : node) (i : nat) (p : node) (first : list node),
        g = Fact_parameter w i p ∧ (first, w) ∈ pw.
Proof.
  induction pw as [ | [first wit] rest IH]; intros a g H;
    [ left; exact H | ].
  cbn [unknown_arity_witness_deps] in H.
  assert (Hpar : ∀ g0,
            g0 ∈ map (fun '(i, p) => Fact_parameter wit i p) (indexed first) ->
            ∃ (w : node) (i : nat) (p : node) (first' : list node),
              g0 = Fact_parameter w i p
              ∧ (first', w) ∈ (first, wit) :: rest).
  { intros g0 Hg0. apply in_map_iff in Hg0 as ([i p] & <- & _).
    exists wit, i, p, first. split; [ reflexivity | left; reflexivity ]. }
  destruct rest as [ | [f2 w2] rest'].
  - cbn [add_facts acc_facts] in H.
    rewrite !in_app_iff in H.
    destruct H as [H | [[H | H] | H]].
    + right. left. destruct H as [<- | H]; [ intros pm; reflexivity | ].
      apply in_map_iff in H as ([j r'] & <- & _). intros pm. reflexivity.
    + right. right. exact (Hpar g H).
    + right. left. destruct H as [<- | []]. intros pm. reflexivity.
    + left. exact H.
  - unfold fresh in H. cbn [add_facts acc_facts acc_next] in H.
    apply IH in H as [H | [H | (w & i & p & first' & Eg & Hin)]].
    + cbn [add_facts acc_facts] in H.
      destruct H as [<- | [<- | H]];
        [ right; left; intros pm; reflexivity
        | right; left; intros pm; reflexivity | ].
      rewrite !in_app_iff in H.
      destruct H as [[] | [[H | H] | H]].
      * right. right. exact (Hpar g H).
      * right. left. destruct H as [<- | []]. intros pm. reflexivity.
      * left. exact H.
    + right. left. exact H.
    + right. right. exists w, i, p, first'.
      split; [ exact Eg | right; exact Hin ].
Qed.

(* So the witnesses of unknown arity of code not tupled, whose map leaves
   their positions, add facts that the map leaves as they are. *)
Lemma facts_moved_unknown (pm : position_map) (id : code_id) (ar : arity)
    (ps rs : list node) (x : node) (a : acc) :
  (∀ (w : node) (i : nat),
     w ∈ fst (fresh_list
                (length (at_least_one_group (group_by_parameter ar ps))) a)
     -> moved pm w i = i) ->
  create_unknown_arity_call_witnesses id false ar ps rs x (facts_moved pm a)
  = (fst (create_unknown_arity_call_witnesses id false ar ps rs x a),
     facts_moved pm
       (snd (create_unknown_arity_call_witnesses id false ar ps rs x a))).
Proof.
  intros Hw.
  set (op := fun a0 =>
               snd (create_unknown_arity_call_witnesses id false ar ps rs x
                      a0)).
  assert (Hop : ∀ (a' : acc) (y : list fact),
            op (more_facts a' y) = more_facts (op a') y).
  { intros a' y. unfold op.
    rewrite FP.create_unknown_arity_call_witnesses_frame. reflexivity. }
  assert (Hfst : ∀ a' : acc,
            fst (create_unknown_arity_call_witnesses id false ar ps rs x a')
            = fst (create_unknown_arity_call_witnesses id false ar ps rs x
                     (facts_cleared a'))).
  { intros a'. rewrite <- (FP.more_facts_cleared a') at 1.
    rewrite FP.create_unknown_arity_call_witnesses_frame. reflexivity. }
  assert (Hsnd : op (facts_moved pm a) = facts_moved pm (op a)).
  { apply FP.frame_moved; [ exact Hop | ]. intros g Hg. unfold op in Hg.
    cbn [create_unknown_arity_call_witnesses] in Hg.
    unfold create_unknown_arity_non_tupled_call_witnesses in Hg.
    set (n := length (at_least_one_group (group_by_parameter ar ps))) in *.
    destruct (fresh_list n (facts_cleared a)) as [ws b] eqn:E.
    cbn [snd] in Hg.
    apply witness_deps_facts in Hg
      as [Hg | [Hg | (w & i & p & first & -> & Hin)]].
    - pose proof (fresh_list_facts n (facts_cleared a)) as Hf.
      rewrite E in Hf. cbn [snd] in Hf. rewrite Hf in Hg. destruct Hg.
    - exact (Hg pm).
    - cbn [moved_fact]. rewrite (Hw w i); [ reflexivity | ].
      apply in_combine_r in Hin.
      assert (Ews : fst (fresh_list n (facts_cleared a))
                    = fst (fresh_list n a)).
      { rewrite <- (FP.more_facts_cleared a) at 2.
        rewrite FP.fresh_list_frame. reflexivity. }
      rewrite <- Ews, E. exact Hin. }
  rewrite (surjective_pairing
             (create_unknown_arity_call_witnesses id false ar ps rs x
                (facts_moved pm a))).
  f_equal; [ | exact Hsnd ].
  rewrite Hfst, (Hfst a). reflexivity.
Qed.

Lemma witness_deps_next (id : code_id) (rs : list node) (x : node) :
  ∀ (pw : list (list node * node)) (a : acc),
    (acc_next a <= acc_next (unknown_arity_witness_deps id rs x pw a))%positive.
Proof.
  induction pw as [ | [first wit] rest IH]; intros a; [ cbn; lia | ].
  cbn [unknown_arity_witness_deps].
  destruct rest as [ | [f2 w2] rest']; [ cbn; lia | ].
  unfold fresh. cbn [add_facts acc_next].
  match goal with
  | |- (_ <= acc_next (unknown_arity_witness_deps _ _ _ _ ?b))%positive =>
      pose proof (IH b) as Hb; cbn [acc_next add_facts] in Hb
  end.
  lia.
Qed.

(* The code dep of the first rebuilt unit, renamed, is that of the unit
   with the parameters that [mask] keeps. *)
Definition cd_mask (r : list (node * node)) (mask : list bool)
    (cd1 cd : code_dep) : Prop :=
  map (renamed r) (cd_params cd1) = filter_kept mask (cd_params cd)
  ∧ renamed r (cd_my_closure cd1) = cd_my_closure cd
  ∧ map (renamed r) (cd_return cd1) = cd_return cd
  ∧ renamed r (cd_exn cd1) = cd_exn cd
  ∧ renamed r (cd_known_arity_call_witness cd1)
    = cd_known_arity_call_witness cd
  ∧ map (renamed r) (cd_unknown_arity_call_witnesses cd1)
    = cd_unknown_arity_call_witnesses cd.

(* The node of the witness of known arity that the preparation of [c1]
   makes from [a1]. *)
Definition prep_known (c1 : code) (a1 : acc) : node :=
  Node_made
    (acc_next
       (snd (fresh_list (length (code_params_kinds c1))
               (snd (fresh (snd (fresh
                  (snd (fresh_list (length (code_result_kinds c1)) a1))))))))).

Lemma facts_moved_note_simple (pm : position_map) (s : simple) (a : acc) :
  facts_moved pm (note_simple s a) = note_simple s (facts_moved pm a).
Proof. destruct s; reflexivity. Qed.

Lemma facts_moved_add_fact (pm : position_map) (g : fact) (a : acc) :
  facts_moved pm (add_fact g a) = add_fact (moved_fact pm g) (facts_moved pm a).
Proof. reflexivity. Qed.

Lemma facts_moved_add_apply (pm : position_map) (env : traverse_env)
    (id : code_id) (c w : node) (b : bool) (a : acc) :
  facts_moved pm (add_apply env id c w b a)
  = add_apply env id c w b (facts_moved pm a).
Proof. unfold add_apply. destruct b; reflexivity. Qed.

(* The number of parameters that [mask] keeps. *)
Definition kept_count (mask : list bool) : nat :=
  length (filter (fun b : bool => b) mask).

Section KeptSteps.

Variable sol : solution.
Variable AP : node -> Prop.
Variables X1 X : finite_map code_dep.

Local Abbreviation sim := (sim sol AP X1 X).
Local Abbreviation stepped := (stepped sol AP X1 X).

(* The witness of known arity of code whose parameters [mask] keeps: the
   relation of the first run's accumulator with its facts moved by [pm],
   whose map of the witness made is the kept positions. *)
Lemma step_known_witness_mask (pm : position_map) (mask : list bool)
    (w0 : node) (r : list (node * node)) (a1 a a1' a' : acc)
    (id : code_id) (ps1 ps rs1 rs : list node) (x1 x w1 w : node) :
  sim r (facts_moved pm a1) a ->
  length mask = length ps ->
  map (renamed r) ps1 = filter_kept mask ps ->
  all_below (acc_next a1) ps1 ->
  nodes_rel r (acc_next a1) rs1 rs -> node_rel r (acc_next a1) x1 x ->
  find (fun q => node_eqb (fst q) (Node_made (acc_next a1))) pm
  = Some (w0, kept_positions mask) ->
  create_known_arity_call_witness id ps1 rs1 x1 a1 = (w1, a1') ->
  create_known_arity_call_witness id ps rs x a = (w, a') ->
  ∃ r', stepped r (facts_moved pm a1) r' (facts_moved pm a1') a'
        ∧ node_rel r' (acc_next a1') w1 w.
Proof.
  intros Hs Hlen Hps Bps Hr Hx Hpm E1 E.
  unfold create_known_arity_call_witness in E1, E.
  destruct (fresh a1) as [v1 b1] eqn:F1, (fresh a) as [v b] eqn:F0.
  assert (Ev1 : v1 = Node_made (acc_next a1)).
  { unfold fresh in F1. injection F1 as <- _. reflexivity. }
  injection E1 as <- <-. injection E as <- <-.
  assert (F1' : fresh (facts_moved pm a1) = (v1, facts_moved pm b1)).
  { rewrite facts_moved_fresh, F1. reflexivity. }
  destruct (step_fresh sol AP X1 X r (facts_moved pm a1) a
              (facts_moved pm b1) b v1 v Hs F1' F0)
    as (r1 & (Hs1 & He1 & Hk1) & Hv & Hbv).
  cbn [acc_next facts_moved] in He1, Hk1, Hbv.
  pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hkeys.
  destruct Hr as [Rr Br]. destruct Hx as [Rx Bx].
  rewrite <- (map_renamed_ext r r1 _ rs1 He1 Br) in Rr.
  rewrite <- (He1 _ Bx) in Rx.
  assert (Bps1 : all_below (acc_next b1) ps1)
    by exact (all_below_mono _ _ _ Hk1 Bps).
  exists r1. split; [ | split; [ exact Hv | exact Hbv ] ].
  split; [ | split; [ exact He1 | exact Hk1 ] ].
  rewrite facts_moved_add.
  apply (sim_add_in sol AP X1 X); [ exact Hs1 | ]. intros g Hg.
  apply in_map_iff in Hg as (g0 & <- & Hg0).
  rewrite fact_nodes_moved.
  apply in_app_or in Hg0 as [Hg | Hg];
    [ | apply in_app_or in Hg as [Hg | Hg] ].
  - apply in_map_iff in Hg as ([i p1] & <- & Hin).
    destruct (kept_indexed r mask ps1 ps i p1 Hlen Hps Hin)
      as (m & Hf & Hm).
    assert (Bp1 : below (acc_next a1) p1)
      by exact (Bps p1 (indexed_in _ _ _ _ Hin)).
    split.
    + cbn [moved_fact rename_fact map_fact].
      rewrite Ev1, (KP.moved_kept pm _ w0 mask i m Hpm Hf), <- Ev1, Hv,
        (He1 _ Bp1).
      apply in_or_app. left. apply in_map_iff. exists (m, renamed r p1).
      split; [ reflexivity | exact Hm ].
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | exact (Bps1 p1 (indexed_in _ _ _ _ Hin)) ].
  - apply in_map_iff in Hg as ([i r1'] & <- & Hin). split.
    + cbn [moved_fact rename_fact map_fact]. rewrite Hv.
      apply in_or_app. right. apply in_or_app. left. apply in_map_iff.
      exists (i, renamed r1 r1'). split; [ reflexivity | ].
      rewrite <- Rr. exact (indexed_in_map (renamed r1) rs1 i r1' Hin).
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | ].
      apply (below_mono (acc_next a1)); [ exact Hk1 | ].
      apply Br. exact (indexed_in _ _ _ _ Hin).
  - destruct Hg as [<- | [<- | []]]; split.
    + cbn [moved_fact rename_fact map_fact]. rewrite Hv, Rx.
      apply in_or_app. right. apply in_or_app. right. left. reflexivity.
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | exact (below_mono _ _ _ Hk1 Bx) ].
    + cbn [moved_fact rename_fact map_fact].
      rewrite Hv, renamed_code_id' by exact Hkeys.
      apply in_or_app. right. apply in_or_app. right. right. left.
      reflexivity.
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | exact I ].
Qed.

(* A call of known arity of code whose parameters [mask] keeps: its
   arguments in the first rebuilt unit are those that [mask] keeps, up to
   poison, and the map of its witness the kept positions. *)
Lemma step_known_widget_mask (pm : position_map) (mask : list bool)
    (w0 : node) (r : list (node * node)) (a1 a a1' a' : acc)
    (env1 env : traverse_env) (ap1 ap : apply_expr) (ret1 ret : list node)
    (exn1 exn w1 w : node) :
  sim r (facts_moved pm a1) a ->
  env_current_code_id env1 = env_current_code_id env ->
  length mask = length (ap_args ap) ->
  Forall2 (arg_le AP) (ap_args ap1) (filter_kept mask (ap_args ap)) ->
  map (renamed r) ret1 = ret -> all_below (acc_next a1) ret1 ->
  renamed r exn1 = exn -> below (acc_next a1) exn1 ->
  find (fun q => node_eqb (fst q) (Node_made (acc_next a1))) pm
  = Some (w0, kept_positions mask) ->
  make_known_arity_apply_widget env1 ap1 ret1 exn1 a1 = (w1, a1') ->
  make_known_arity_apply_widget env ap ret exn a = (w, a') ->
  ∃ r', stepped r (facts_moved pm a1) r' (facts_moved pm a1') a'
        ∧ renamed r' w1 = w ∧ below (acc_next a1') w1.
Proof.
  intros Hs Hc Hlen Hargs Hret Hbret Hexn Hbexn Hpm E1 E.
  unfold make_known_arity_apply_widget in E1, E.
  destruct (fresh a1) as [wit1 b1] eqn:F1, (fresh a) as [wit b] eqn:F0.
  destruct (fresh b1) as [cal1 c1] eqn:G1, (fresh b) as [cal c] eqn:G0.
  destruct (fresh c1) as [an1 d1] eqn:H1, (fresh c) as [an d] eqn:H0.
  assert (Ewit : wit1 = Node_made (acc_next a1)).
  { unfold fresh in F1. injection F1 as <- _. reflexivity. }
  injection E1 as <- <-. injection E as <- <-.
  assert (F1' : fresh (facts_moved pm a1) = (wit1, facts_moved pm b1))
    by (rewrite facts_moved_fresh, F1; reflexivity).
  assert (G1' : fresh (facts_moved pm b1) = (cal1, facts_moved pm c1))
    by (rewrite facts_moved_fresh, G1; reflexivity).
  assert (H1' : fresh (facts_moved pm c1) = (an1, facts_moved pm d1))
    by (rewrite facts_moved_fresh, H1; reflexivity).
  destruct (step_fresh sol AP X1 X r _ a _ b wit1 wit Hs F1' F0)
    as (r1 & S1 & Hw1 & Hb1).
  destruct (step_fresh sol AP X1 X r1 _ b _ c cal1 cal (proj1 S1) G1' G0)
    as (r2 & S2 & Hw2 & Hb2).
  destruct (step_fresh sol AP X1 X r2 _ c _ d an1 an (proj1 S2) H1' H0)
    as (r3 & S3 & Hw3 & Hb3).
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S1 S2) as S12.
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S12 S3) as S.
  destruct S as (Hs3 & He & Hk).
  destruct S2 as (_ & He2 & Hk2). destruct S3 as (_ & He3 & Hk3).
  cbn [acc_next facts_moved] in He, Hk, He2, Hk2, He3, Hk3, Hb1, Hb2, Hb3.
  pose proof (sim_keys _ _ _ _ _ _ _ Hs3) as Hkeys.
  assert (Rw : renamed r3 wit1 = wit).
  { rewrite (He3 _ (below_mono _ _ _ Hk2 Hb1)), (He2 _ Hb1). exact Hw1. }
  assert (Rc : renamed r3 cal1 = cal).
  { rewrite (He3 _ Hb2). exact Hw2. }
  assert (Rret : map (renamed r3) ret1 = ret).
  { rewrite (map_renamed_ext r r3 _ ret1 He Hbret). exact Hret. }
  assert (Rexn : renamed r3 exn1 = exn).
  { rewrite (He _ Hbexn). exact Hexn. }
  assert (Bk : (acc_next a1 <= acc_next d1)%positive) by lia.
  exists r3. split; [ | split; [ exact Hw3 | ] ].
  - split; [ | split; [ exact He | ] ].
    + rewrite facts_moved_cond_alias, facts_moved_add,
        facts_moved_note_simples.
      apply step_cond_alias; [ | exact Hc | exact Hw3 | exact Rw | | ].
      * apply sim_add.
        -- apply sim_notes; [ exact Hs3 | ].
           eapply incl_tran; [ | apply simple_symbols_filter_kept ].
           apply (symbols_forall2 (arg_le AP));
             [ apply (arg_le_symbols AP) | exact Hargs ].
        -- intros g Hg. apply in_map_iff in Hg as (g0 & <- & Hg).
           rewrite fact_nodes_moved.
           destruct (note_simples_fields (ap_args ap1) (facts_moved pm d1))
             as (Hn & _).
           rewrite Hn.
           change (acc_next (facts_moved pm d1)) with (acc_next d1).
           apply in_app_or in Hg as [Hg | Hg];
             [ | apply in_app_or in Hg as [Hg | Hg] ].
           ++ apply in_map_iff in Hg as ([i s1] & <- & Hin).
              destruct (indexed_forall2 _ _ _ _ _ Hargs Hin)
                as (s & Hs' & Hle).
              destruct (kept_indexed_any mask (ap_args ap) i s Hlen Hs')
                as (m & Hf & Hm).
              split.
              ** cbn [moved_fact].
                 rewrite Ewit, (KP.moved_kept pm _ w0 mask i m Hpm Hf),
                   <- Ewit.
                 apply (argument_fact_ok sol AP r3 s1 s m wit1 wit); auto.
                 apply in_or_app. left. apply in_map_iff.
                 exists (m, s). split; [ reflexivity | exact Hm ].
              ** intros x Hx. cbn in Hx.
                 destruct Hx as [<- | [<- | []]];
                   [ destruct s1; cbn; auto | ].
                 apply (below_mono (acc_next b1)); [ lia | exact Hb1 ].
           ++ apply in_map_iff in Hg as ([i x1] & <- & Hin). split.
              ** apply fact_ok_here. apply in_or_app. right. apply in_or_app.
                 left. cbn [moved_fact rename_fact map_fact]. rewrite Rw.
                 apply in_map_iff. exists (i, renamed r3 x1).
                 split; [ reflexivity | ].
                 rewrite <- Rret.
                 exact (indexed_in_map (renamed r3) ret1 i x1 Hin).
              ** intros x Hx. cbn in Hx. destruct Hx as [<- | [<- | []]].
                 --- apply (below_mono (acc_next a1)); [ lia | ].
                     apply Hbret. exact (indexed_in _ _ _ _ Hin).
                 --- apply (below_mono (acc_next b1)); [ lia | exact Hb1 ].
           ++ assert (Bw : below (acc_next d1) wit1)
                by (apply (below_mono (acc_next b1)); [ lia | exact Hb1 ]).
              assert (Bc : below (acc_next d1) cal1)
                by (apply (below_mono (acc_next c1)); [ lia | exact Hb2 ]).
              destruct Hg as [<- | [<- | [<- | []]]];
                (split; [ apply fact_ok_here; apply in_or_app; right;
                          apply in_or_app; right;
                          cbn [moved_fact rename_fact map_fact];
                          rewrite ?Rw, ?Rc, ?Rexn; cbn; auto | ]);
                intros x Hx; cbn in Hx; intuition (subst; auto).
              apply (below_mono (acc_next a1)); [ lia | exact Hbexn ].
      * apply (below_mono (acc_next d1));
          [ cbn; rewrite acc_next_note_simples; cbn [acc_next facts_moved];
            lia
          | exact Hb3 ].
      * apply (below_mono (acc_next b1));
          [ cbn; rewrite acc_next_note_simples; cbn [acc_next facts_moved];
            lia
          | exact Hb1 ].
    + cbn [acc_next facts_moved]. rewrite acc_next_cond_alias. cbn.
      rewrite acc_next_note_simples. lia.
  - rewrite acc_next_cond_alias. cbn. rewrite acc_next_note_simples.
    exact Hb3.
Qed.

(* The run of the unit makes a node for each entry of [mask], that of the
   first rebuilt unit one for each entry kept: the nodes of the first run,
   renamed, are those that [mask] keeps of the unit's. *)
Lemma step_fresh_list_mask (mask : list bool) :
  ∀ (r : list (node * node)) (a1 a a1' a' : acc) (xs1 xs : list node),
    sim r a1 a ->
    fresh_list (kept_count mask) a1 = (xs1, a1') ->
    fresh_list (length mask) a = (xs, a') ->
    ∃ r', stepped r a1 r' a1' a'
          ∧ map (renamed r') xs1 = filter_kept mask xs
          ∧ all_below (acc_next a1') xs1.
Proof.
  induction mask as [ | keep mask IH];
    intros r a1 a a1' a' xs1 xs Hs E1 E.
  - cbn in E1, E. injection E1 as <- <-. injection E as <- <-.
    exists r. split; [ apply stepped_refl; exact Hs | ].
    split; [ reflexivity | intros n Hn; destruct Hn ].
  - cbn [length fresh_list] in E.
    destruct (fresh a) as [x b] eqn:F0.
    destruct (fresh_list (length mask) b) as [ys c] eqn:G0.
    injection E as <- <-.
    unfold kept_count in E1, IH. destruct keep.
    + cbn [filter length fresh_list] in E1.
      destruct (fresh a1) as [x1 b1] eqn:F1.
      destruct (fresh_list (length (filter (fun b : bool => b) mask)) b1)
        as [ys1 c1] eqn:G1.
      injection E1 as <- <-.
      destruct (step_fresh sol AP X1 X r a1 a b1 b x1 x Hs F1 F0)
        as (r1 & Hst1 & Hx & Hb).
      destruct (IH r1 b1 b c1 c ys1 ys (proj1 Hst1) G1 G0)
        as (r2 & Hst2 & Hys & Hbs).
      exists r2.
      split; [ eapply stepped_trans; [ exact Hst1 | exact Hst2 ] | ].
      destruct Hst2 as (_ & He2 & Hk2). split.
      * cbn [map filter_kept]. rewrite (He2 x1 Hb), Hx, Hys. reflexivity.
      * apply all_below_cons.
        split; [ exact (below_mono _ _ _ Hk2 Hb) | exact Hbs ].
    + cbn [filter] in E1.
      assert (Hs' : sim r a1 b).
      { apply (sim_grow sol AP X1 X r a1 a b Hs).
        pose proof (grows_fresh a) as Hg. rewrite F0 in Hg. exact Hg. }
      destruct (IH r a1 b a1' c xs1 ys Hs' E1 G0) as (r' & Hst & Hys & Hbs).
      exists r'. split; [ exact Hst | ].
      split; [ cbn [filter_kept]; exact Hys | exact Hbs ].
Qed.


Lemma step_non_tupled_witnesses_mask (r : list (node * node))
    (a1 a a1' a' : acc) (id : code_id) (arity1 arity : arity)
    (ps1 ps rs1 rs : list node) (x1 x : node) (ws1 ws : list node) :
  sim r a1 a -> all_below (acc_next a1) ps1 ->
  groups_prefix (renamed r)
    (at_least_one_group (group_by_parameter arity1 ps1))
    (at_least_one_group (group_by_parameter arity ps)) ->
  prefix_rel r (acc_next a1) rs1 rs -> node_rel r (acc_next a1) x1 x ->
  create_unknown_arity_non_tupled_call_witnesses id arity1 ps1 rs1 x1 a1
  = (ws1, a1') ->
  create_unknown_arity_non_tupled_call_witnesses id arity ps rs x a
  = (ws, a') ->
  ∃ r', stepped r a1 r' a1' a' ∧ nodes_rel r' (acc_next a1') ws1 ws.
Proof.
  intros Hs Bp Hg Hr Hx E1 E.
  unfold create_unknown_arity_non_tupled_call_witnesses in E1, E.
  set (gs1 := at_least_one_group (group_by_parameter arity1 ps1)) in *.
  set (gs := at_least_one_group (group_by_parameter arity ps)) in *.
  assert (Hlen : length gs = length gs1)
    by exact (eq_sym (Forall2_length Hg)).
  rewrite Hlen in E.
  destruct (fresh_list (length gs1) a1) as [vs1 b1] eqn:G1.
  destruct (fresh_list (length gs1) a) as [vs b] eqn:G0.
  injection E1 as <- <-. injection E as <- <-.
  destruct (step_fresh_list sol AP X1 X (length gs1) r a1 a b1 b vs1 vs Hs G1
              G0)
    as (r1 & (Hs1 & He1 & Hk1) & Hv & Hbv).
  assert (Hg1 : groups_prefix (renamed r1) gs1 gs).
  { apply (groups_prefix_ext (renamed r)); [ | exact Hg ].
    intros g y Hgi Hy. apply He1. apply Bp.
    exact (groups_in arity1 ps1 g y Hgi Hy). }
  destruct (step_witness_deps_le sol AP X1 X id rs1 rs x1 x (combine gs1 vs1)
              (combine gs vs) r1 b1 b Hs1)
    as (r2 & (Hs2 & He2 & Hk2)).
  - apply forall2_pw_le; [ exact Hg1 | | exact Hbv | exact Hv ].
    intros g y Hgi Hy. apply (below_mono (acc_next a1)); [ exact Hk1 | ].
    apply Bp. exact (groups_in arity1 ps1 g y Hgi Hy).
  - exact (prefix_rel_ext _ _ _ _ _ _ He1 Hk1 Hr).
  - exact (node_rel_ext _ _ _ _ _ _ He1 Hk1 Hx).
  - exists r2. split; [ split; [ exact Hs2 | split; [ | lia ] ] | ].
    + exact (ext_trans _ _ _ _ _ Hk1 He1 He2).
    + exact (nodes_rel_ext _ _ _ _ _ _ He2 Hk2 (conj Hv Hbv)).
Qed.

(* The preparation of code [c1] of the first rebuilt unit, not tupled,
   whose parameters are those that [mask] keeps of the parameters of the
   code [c] of the unit, not tupled, with its results, and whose arity
   cuts any list of its parameters as that of [c] cuts a list of which it
   is the kept nodes, each group the first nodes of a group. The map of
   the witness of known arity made is the kept positions, and that of the
   other nodes made leaves their positions. *)
Lemma step_prepare_code_mask (pm : position_map) (mask : list bool)
    (w0 : node) (r : list (node * node)) (a1 a : acc) (id : code_id)
    (c1 c : code) :
  sim r (facts_moved pm a1) a ->
  code_is_tupled c1 = false -> code_is_tupled c = false ->
  length (code_result_kinds c1) = length (code_result_kinds c) ->
  length mask = length (code_params_kinds c) ->
  kept_count mask = length (code_params_kinds c1) ->
  (∀ (f : node -> node) (l1 l : list node),
     length l1 = length (code_params_kinds c1) ->
     length l = length (code_params_kinds c) ->
     map f l1 = filter_kept mask l ->
     groups_prefix f
       (at_least_one_group (group_by_parameter (code_params_arity c1) l1))
       (at_least_one_group (group_by_parameter (code_params_arity c) l))) ->
  find (fun q => node_eqb (fst q) (prep_known c1 a1)) pm
  = Some (w0, kept_positions mask) ->
  (∀ (k : positive) (i : nat),
     Node_made k <> prep_known c1 a1 -> (acc_next a1 <= k)%positive ->
     (k < acc_next (prepare_code id c1 a1))%positive ->
     moved pm (Node_made k) i = i) ->
  ∃ r' b1 b cd1 cd,
    prepare_code id c1 a1 = add_code_dep id cd1 b1
    ∧ prepare_code id c a = add_code_dep id cd b
    ∧ stepped r (facts_moved pm a1) r' (facts_moved pm b1) b
    ∧ all_below (acc_next b1) (cd_nodes cd1)
    ∧ cd_mask r' mask cd1 cd.
Proof.
  intros Hs Ht1 Ht Hres Hmask Hkept Hgr Hpm Hoth.
  unfold prepare_code. rewrite Ht1, Ht.
  destruct (fresh_list (length (code_result_kinds c1)) a1) as [rs1 b1] eqn:G1,
    (fresh_list (length (code_result_kinds c)) a) as [rs b] eqn:G0.
  assert (G1' : fresh_list (length (code_result_kinds c)) (facts_moved pm a1)
                = (rs1, facts_moved pm b1)).
  { rewrite facts_moved_fresh_list, <- Hres, G1. reflexivity. }
  destruct (step_fresh_list sol AP X1 X _ r _ a _ b rs1 rs Hs G1' G0)
    as (r1 & S1 & Hrs & Brs).
  destruct (fresh b1) as [x1 e1] eqn:F1, (fresh b) as [x e0] eqn:F0.
  assert (F1' : fresh (facts_moved pm b1) = (x1, facts_moved pm e1))
    by (rewrite facts_moved_fresh, F1; reflexivity).
  destruct (step_fresh sol AP X1 X r1 _ b _ e0 x1 x (proj1 S1) F1' F0)
    as (r2 & S2 & Hx & Hbx).
  destruct (fresh e1) as [m1 d1] eqn:H1, (fresh e0) as [m d] eqn:H0.
  assert (H1' : fresh (facts_moved pm e1) = (m1, facts_moved pm d1))
    by (rewrite facts_moved_fresh, H1; reflexivity).
  destruct (step_fresh sol AP X1 X r2 _ e0 _ d m1 m (proj1 S2) H1' H0)
    as (r3 & S3 & Hm & Hbm).
  destruct (fresh_list (length (code_params_kinds c1)) d1) as [ps1 f1] eqn:J1,
    (fresh_list (length (code_params_kinds c)) d) as [ps f0] eqn:J0.
  assert (J1' : fresh_list (kept_count mask) (facts_moved pm d1)
                = (ps1, facts_moved pm f1))
    by (rewrite facts_moved_fresh_list, Hkept, J1; reflexivity).
  assert (J0' : fresh_list (length mask) d = (ps, f0))
    by (rewrite Hmask; exact J0).
  destruct (step_fresh_list_mask mask r3 _ d _ f0 ps1 ps (proj1 S3) J1' J0')
    as (r4 & S4 & Hps & Bps).
  assert (Lps1 : length ps1 = length (code_params_kinds c1)).
  { pose proof (fresh_list_length (length (code_params_kinds c1)) d1) as L.
    rewrite J1 in L. exact L. }
  assert (Lps : length ps = length (code_params_kinds c)).
  { pose proof (fresh_list_length (length (code_params_kinds c)) d) as L.
    rewrite J0 in L. exact L. }
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S1 S2) as S12.
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S12 S3) as S13.
  destruct S2 as (_ & He2 & Hk2). destruct S3 as (_ & He3 & Hk3).
  destruct S4 as (Hs4 & He4 & Hk4). destruct S1 as (_ & He1 & Hk1).
  cbn [acc_next facts_moved] in He1, Hk1, He2, Hk2, He3, Hk3, He4, Hk4, Brs,
    Hbx, Hbm, Bps.
  assert (Nrs : nodes_rel r4 (acc_next f1) rs1 rs).
  { apply (nodes_rel_ext r1 r4 (acc_next b1)); [ | lia | exact (conj Hrs Brs) ].
    exact (ext_trans r1 r3 r4 (acc_next b1) (acc_next d1) ltac:(lia)
             (ext_trans _ _ _ _ _ Hk2 He2 He3) He4). }
  assert (Nx : node_rel r4 (acc_next f1) x1 x).
  { apply (node_rel_ext r2 r4 (acc_next e1)); [ | lia | split; auto ].
    exact (ext_trans _ _ _ _ _ Hk3 He3 He4). }
  assert (Nm : node_rel r4 (acc_next f1) m1 m).
  { apply (node_rel_ext r3 r4 (acc_next d1)); [ exact He4 | lia
                                              | split; auto ]. }
  assert (Ek : prep_known c1 a1 = Node_made (acc_next f1)).
  { unfold prep_known. rewrite G1. cbn [snd]. rewrite F1. cbn [snd].
    rewrite H1. cbn [snd]. rewrite J1. reflexivity. }
  rewrite Ek in Hpm, Hoth.
  destruct (create_known_arity_call_witness id ps1 rs1 x1 f1) as [k1 g1]
    eqn:K1.
  destruct (create_known_arity_call_witness id ps rs x f0) as [k g0] eqn:K0.
  assert (Ng1 : acc_next g1 = Pos.succ (acc_next f1)).
  { unfold create_known_arity_call_witness, fresh in K1.
    injection K1 as _ <-. reflexivity. }
  destruct (step_known_witness_mask pm mask w0 r4 f1 f0 g1 g0 id ps1 ps rs1 rs
              x1 x k1 k Hs4 ltac:(rewrite Lps; exact Hmask) Hps Bps Nrs Nx Hpm
              K1 K0)
    as (r5 & (Hs5 & He5 & Hk5) & Nk).
  cbn [acc_next facts_moved] in He5, Hk5.
  destruct (create_unknown_arity_call_witnesses id false
              (code_params_arity c1) ps1 rs1 x1 g1) as [us1 h1] eqn:U1.
  destruct (create_unknown_arity_call_witnesses id false
              (code_params_arity c) ps rs x g0) as [us h0] eqn:U0.
  assert (Hpc : acc_next (prepare_code id c1 a1) = acc_next h1).
  { unfold prepare_code. rewrite Ht1, G1. cbv beta iota zeta.
    rewrite F1. cbv beta iota zeta. rewrite H1. cbv beta iota zeta.
    rewrite J1. cbv beta iota zeta. rewrite K1. cbv beta iota zeta.
    rewrite U1. reflexivity. }
  assert (Nh1 : (acc_next g1 <= acc_next h1)%positive).
  { cbn [create_unknown_arity_call_witnesses] in U1.
    unfold create_unknown_arity_non_tupled_call_witnesses in U1.
    destruct (fresh_list _ g1) as [ws q] eqn:Q.
    injection U1 as _ <-.
    pose proof (grows_fresh_list
                  (length (at_least_one_group
                             (group_by_parameter (code_params_arity c1) ps1)))
                  g1) as G. rewrite Q in G.
    destruct G as (_ & _ & _ & _ & _ & Gk). cbn [snd] in Gk.
    pose proof (witness_deps_next id rs1 x1
                  (combine (at_least_one_group
                              (group_by_parameter (code_params_arity c1) ps1))
                     ws) q) as Gq.
    lia. }
  assert (U1' : create_unknown_arity_call_witnesses id false
                  (code_params_arity c1) ps1 rs1 x1 (facts_moved pm g1)
                = (us1, facts_moved pm h1)).
  { rewrite facts_moved_unknown; [ rewrite U1; reflexivity | ].
    intros w i Hw.
    destruct (fresh_list_range _ _ _ Hw) as (kk & -> & Hl & Hu).
    apply Hoth.
    - intros E. injection E as E. rewrite E in Hl. lia.
    - lia.
    - rewrite Hpc.
      cbn [create_unknown_arity_call_witnesses] in U1.
      unfold create_unknown_arity_non_tupled_call_witnesses in U1.
      destruct (fresh_list _ g1) as [ws q] eqn:Q. cbn [snd] in Hu.
      injection U1 as _ <-.
      pose proof (witness_deps_next id rs1 x1
                    (combine (at_least_one_group
                                (group_by_parameter (code_params_arity c1)
                                   ps1))
                       ws) q) as Gq.
      lia. }
  assert (Bps5 : all_below (acc_next g1) ps1)
    by exact (all_below_mono _ _ _ Hk5 Bps).
  assert (Hps5 : map (renamed r5) ps1 = filter_kept mask ps)
    by (rewrite (map_renamed_ext r4 r5 _ ps1 He5 Bps); exact Hps).
  assert (Nrs5 : nodes_rel r5 (acc_next g1) rs1 rs)
    by exact (nodes_rel_ext _ _ _ _ _ _ He5 Hk5 Nrs).
  assert (Prs5 : prefix_rel r5 (acc_next g1) rs1 rs).
  { destruct Nrs5 as [Rr Br]. split; [ | exact Br ].
    assert (L : length rs1 = length rs)
      by (rewrite <- Rr; symmetry; apply length_map).
    rewrite Rr, L, firstn_all. reflexivity. }
  destruct (step_non_tupled_witnesses_mask r5 (facts_moved pm g1) g0
              (facts_moved pm h1) h0 id (code_params_arity c1)
              (code_params_arity c) ps1 ps rs1 rs x1 x us1 us Hs5 Bps5
              (Hgr (renamed r5) ps1 ps Lps1 Lps Hps5) Prs5
              (node_rel_ext _ _ _ _ _ _ He5 Hk5 Nx) U1' U0)
    as (r6 & (Hs6 & He6 & Hk6) & Nus).
  cbn [acc_next facts_moved] in He6, Hk6, Nus.
  pose proof (sim_keys _ _ _ _ _ _ _ Hs6) as Hkeys.
  exists r6, (add_fact (Fact_any_source (Node_code_id id)) h1),
    (add_fact (Fact_any_source (Node_code_id id)) h0),
    {| cd_params := ps1; cd_my_closure := m1; cd_return := rs1;
       cd_exn := x1; cd_known_arity_call_witness := k1;
       cd_unknown_arity_call_witnesses := us1 |},
    {| cd_params := ps; cd_my_closure := m; cd_return := rs;
       cd_exn := x; cd_known_arity_call_witness := k;
       cd_unknown_arity_call_witnesses := us |}.
  assert (He46 : ext r4 r6 (acc_next f1)) by
    exact (ext_trans _ _ _ _ _ Hk5 He5 He6).
  split; [ reflexivity | split; [ reflexivity | split; [ | split ] ] ].
  - split; [ | split ].
    + change (facts_moved pm (add_fact (Fact_any_source (Node_code_id id)) h1))
        with (add_facts [Fact_any_source (Node_code_id id)]
                (facts_moved pm h1)).
      apply (sim_add_in sol AP X1 X); [ exact Hs6 | ]. intros g0' [<- | []].
      split; [ left; cbn [rename_fact map_fact];
               rewrite renamed_code_id' by exact Hkeys; reflexivity | ].
      intros n Hn. cbn in Hn. destruct Hn as [<- | []]. exact I.
    + destruct S13 as (_ & He13 & Hk13). cbn [acc_next facts_moved] in *.
      exact (ext_trans _ _ _ _ _ Hk13 He13
               (ext_trans _ _ _ _ _ Hk4 He4 He46)).
    + cbn. lia.
  - cbn [acc_next add_fact add_facts]. unfold cd_nodes.
    cbn [cd_params cd_my_closure cd_return cd_exn
         cd_known_arity_call_witness cd_unknown_arity_call_witnesses].
    apply all_below_app. split; [ | apply all_below_cons; split;
      [ | apply all_below_app; split; [ | apply all_below_cons; split;
        [ | apply all_below_cons; split ] ] ] ].
    + apply (all_below_mono (acc_next f1)); [ lia | exact Bps ].
    + apply (below_mono (acc_next d1)); [ lia | exact Hbm ].
    + apply (all_below_mono (acc_next b1)); [ lia | exact Brs ].
    + apply (below_mono (acc_next e1)); [ lia | exact Hbx ].
    + apply (below_mono (acc_next g1)); [ lia | exact (proj2 Nk) ].
    + exact (proj2 Nus).
  - unfold cd_mask.
    cbn [cd_params cd_my_closure cd_return cd_exn
         cd_known_arity_call_witness cd_unknown_arity_call_witnesses].
    rewrite (map_renamed_ext r4 r6 _ ps1 He46 Bps).
    destruct (nodes_rel_ext _ _ _ _ _ _ He46 (Pos.le_refl _) Nrs)
      as [Rrs _].
    destruct (node_rel_ext _ _ _ _ _ _ He46 (Pos.le_refl _) Nx) as [Rx _].
    destruct (node_rel_ext _ _ _ _ _ _ He46 (Pos.le_refl _) Nm) as [Rm _].
    destruct (node_rel_ext _ _ _ _ _ _ He6 Hk6 Nk) as [Rk _].
    destruct Nus as [Rus _].
    repeat split; assumption.
Qed.

(* The call of code whose parameters [mask] keeps, by the route of
   [step_call_kind_le]: the arguments of the call of the first rebuilt
   unit those that [mask] keeps, up to poison, and the map of the witness
   of the call the kept positions. *)
Lemma step_call_kind_mask (pm : position_map) (mask : list bool)
    (w0 : node) (r : list (node * node)) (a1 a : acc)
    (env1 env : traverse_env) (ap1 ap : apply_expr) (ret1 ret : list node)
    (exn1 exn : node) :
  sim r (facts_moved pm a1) a ->
  env_current_code_id env1 = env_current_code_id env ->
  env_should_preserve_direct_calls env1 = env_should_preserve_direct_calls env
  -> env_unit_code_ids env1 = env_unit_code_ids env ->
  ap_callee ap1 = ap_callee ap ->
  ap_call_kind ap1 <> Indirect_unknown_arity ->
  length mask = length (ap_args ap) ->
  Forall2 (arg_le AP) (ap_args ap1) (filter_kept mask (ap_args ap)) ->
  map (renamed r) ret1 = ret -> all_below (acc_next a1) ret1 ->
  renamed r exn1 = exn -> below (acc_next a1) exn1 ->
  ck_rel X1 X (env_should_preserve_direct_calls env)
    (env_unit_code_ids env)
    (ap_call_kind ap1) (ap_call_kind ap) ->
  find (fun q => node_eqb (fst q) (Node_made (acc_next a1))) pm
  = Some (w0, kept_positions mask) ->
  ∃ r', stepped r (facts_moved pm a1) r'
          (facts_moved pm (traverse_call_kind env1 ap1 exn1 ret1 a1))
          (traverse_call_kind env ap exn ret a).
Proof.
  intros Hs Hc Hp Hu Hcal Hnu Hlen Hargs Hret Hbret Hexn Hbexn Hck Hpm.
  unfold traverse_call_kind. rewrite Hcal, Hp, Hu.
  set (closure := node_of_simple (ap_callee ap)).
  pose proof (sim_note sol AP X1 X r (facts_moved pm a1) a (ap_callee ap)
                (ap_callee ap) Hs (incl_refl _)) as Hs0.
  rewrite <- facts_moved_note_simple in Hs0.
  set (b1 := note_simple (ap_callee ap) a1) in *.
  set (b := note_simple (ap_callee ap) a) in *.
  assert (Hb1 : acc_next b1 = acc_next a1)
    by (unfold b1; destruct (ap_callee ap); reflexivity).
  rewrite <- Hb1 in Hbret, Hbexn, Hpm.
  assert (Known : ∀ (k : closure_entry_point),
    ∃ r1 w1 w c1 c,
      make_known_arity_apply_widget env1 ap1 ret1 exn1 b1 = (w1, c1)
      ∧ make_known_arity_apply_widget env ap ret exn b = (w, c)
      ∧ stepped r (facts_moved pm b1) r1
          (add_fact (Fact_accessor w1 (Field_call_witness k) closure)
             (facts_moved pm c1))
          (add_fact (Fact_accessor w (Field_call_witness k) closure) c)
      ∧ renamed r1 w1 = w ∧ below (acc_next c1) w1).
  { intros k.
    destruct (make_known_arity_apply_widget env1 ap1 ret1 exn1 b1)
      as [w1 c1] eqn:K1.
    destruct (make_known_arity_apply_widget env ap ret exn b) as [w c] eqn:K0.
    destruct (step_known_widget_mask pm mask w0 r b1 b c1 c env1 env ap1 ap
                ret1 ret exn1 exn w1 w Hs0 Hc Hlen Hargs Hret Hbret Hexn Hbexn
                Hpm K1 K0)
      as (r1 & (Hs1 & He1 & Hk1) & Hw & Hbw).
    exists r1, w1, w, c1, c. split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ | split; [ exact Hw | exact Hbw ] ].
    split; [ | split; [ exact He1 | cbn; cbn in Hk1; exact Hk1 ] ].
    apply sim_add; [ exact Hs1 | ]. intros g [<- | []].
    pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hk.
    split; [ apply fact_ok_here; cbn [rename_fact map_fact]; unfold closure;
             rewrite Hw, renamed_simple by exact Hk; left; reflexivity | ].
    intros n0 [<- | [<- | []]]; [ cbn; exact Hbw | unfold closure ].
    destruct (ap_callee ap); cbn; auto. }
  assert (Hck' := Hck).
  assert (Fix : ∀ (r1 : list (node * node)) (a1' a' : acc),
            stepped r (facts_moved pm b1) r1 a1' a' ->
            stepped r (facts_moved pm a1) r1 a1' a').
  { intros r1 a1' a' (Hs1 & He1 & Hk1).
    split; [ exact Hs1 | ].
    change (acc_next (facts_moved pm a1)) with (acc_next a1).
    change (acc_next (facts_moved pm b1)) with (acc_next b1) in He1, Hk1.
    rewrite Hb1 in He1, Hk1. split; assumption. }
  destruct (ap_call_kind ap1) as [id1 | | ids1] eqn:Ck1,
    (ap_call_kind ap) as [id | | ids] eqn:Ck; cbn in Hck; try contradiction.
  - (* Direct, Direct *)
    destruct (Known Known_arity_code_pointer)
      as (r1 & w1 & w & c1 & c & -> & -> & S1 & Hw & Hbw).
    cbv beta iota zeta.
    destruct S1 as (Hs1 & He1 & Hk1).
    set (d1 := add_fact _ (facts_moved pm c1)) in *.
    set (d := add_fact _ c) in *.
    assert (Hbw' : below (acc_next d1) w1) by exact Hbw.
    assert (Hcl : renamed r1 closure = closure)
      by (unfold closure; apply renamed_simple;
          exact (sim_keys _ _ _ _ _ _ _ Hs1)).
    assert (Hbcl : below (acc_next d1) closure)
      by (unfold closure; destruct (ap_callee ap); cbn; auto).
    destruct Hck as [[<- Hok] | [Hpn Hin]].
    + assert (Step : ∀ b0, ∃ r2,
                 stepped r1 d1 r2 (add_apply env1 id1 closure w1 b0 d1)
                   (add_apply env id1 closure w b0 d))
        by (intros b0;
            exact (step_add_apply sol AP X1 X r1 d1 d env1 env id1
                     closure closure w1 w b0 Hs1 Hc Hcl Hbcl Hw Hbw' Hok)).
      destruct (env_should_preserve_direct_calls env);
        [ destruct (Step false) as (r2 & S2)
        | | destruct (Step true) as (r2 & S2) ].
      * exists r2. rewrite facts_moved_add_apply, facts_moved_add_fact.
        apply Fix. eapply stepped_trans; [ | exact S2 ].
        split; [ exact Hs1 | split; [ exact He1 | exact Hk1 ] ].
      * destruct (negb (among id1 (env_unit_code_ids env))).
        -- destruct (Step false) as (r2 & S2). exists r2.
           rewrite facts_moved_add_apply, facts_moved_add_fact.
           apply Fix. eapply stepped_trans; [ | exact S2 ].
           split; [ exact Hs1 | split; [ exact He1 | exact Hk1 ] ].
        -- exists r1. rewrite facts_moved_add_fact. apply Fix.
           split; [ exact Hs1 | split; [ exact He1 | exact Hk1 ] ].
      * exists r2. rewrite facts_moved_add_apply, facts_moved_add_fact.
        apply Fix. eapply stepped_trans; [ | exact S2 ].
        split; [ exact Hs1 | split; [ exact He1 | exact Hk1 ] ].
    + rewrite Hpn, Hin. cbn [negb]. exists r1.
      rewrite facts_moved_add_fact. apply Fix.
      split; [ | split; [ exact He1 | exact Hk1 ] ].
      destruct (negb (among id (env_unit_code_ids env)));
        [ exact (sim_grow _ _ _ _ _ _ _ _ Hs1 (grows_add_apply _ _ _ _ _ _))
        | exact Hs1 ].
  - (* Direct, known arity *)
    destruct Hck as [Hpn Hin]. rewrite Hpn, Hin. cbn [negb].
    destruct (Known Known_arity_code_pointer)
      as (r1 & w1 & w & c1 & c & -> & -> & S1 & Hw & Hbw).
    cbv beta iota zeta.
    exists r1. rewrite facts_moved_add_fact. apply Fix. exact S1.
  - (* known arity, Direct *)
    destruct (Known Known_arity_code_pointer)
      as (r1 & w1 & w & c1 & c & -> & -> & S1 & Hw & Hbw).
    cbv beta iota zeta.
    exists r1. rewrite facts_moved_add_fact. apply Fix.
    destruct S1 as (Hs1 & He1 & Hk1).
    split; [ | split; [ exact He1 | exact Hk1 ] ].
    destruct (env_should_preserve_direct_calls env);
      try (destruct (negb (among id (env_unit_code_ids env))));
      first [ exact Hs1
            | exact (sim_grow _ _ _ _ _ _ _ _ Hs1 (grows_add_apply _ _ _ _ _ _))
              ].
  - (* known arity, known arity *)
    destruct (Known Known_arity_code_pointer)
      as (r1 & w1 & w & c1 & c & -> & -> & S1 & Hw & Hbw).
    cbv beta iota zeta.
    exists r1. rewrite facts_moved_add_fact. apply Fix. exact S1.
Qed.

End KeptSteps.

(* ======================================================================== *)
(* The code that the first rebuild gives                                    *)
(* ======================================================================== *)

(* The sizes of the groups of the parameters that [mask] keeps, each
   parameter of one component. *)
Definition mask_sizes (mask : list bool) : list nat :=
  map (fun b : bool => if b then 1%nat else 0%nat) mask.

Lemma group_by_sizes_ones {A : Type} (l : list A) :
  group_by_sizes (repeat 1%nat (length l)) l = map (fun x => [x]) l.
Proof.
  induction l as [ | x l IH]; [ reflexivity | ].
  cbn [length repeat group_by_sizes firstn skipn]. rewrite IH. reflexivity.
Qed.

Lemma groups_prefix_mask (f : node -> node) (mask : list bool) :
  ∀ (l1 l : list node),
    length l = length mask -> map f l1 = filter_kept mask l ->
    groups_prefix f (group_by_sizes (mask_sizes mask) l1)
      (map (fun x => [x]) l).
Proof.
  induction mask as [ | b mask IH]; intros l1 l Hlen Hm.
  - destruct l; [ | discriminate Hlen ].
    destruct l1; [ constructor | discriminate Hm ].
  - destruct l as [ | x l]; [ discriminate Hlen | ].
    cbn [length] in Hlen. injection Hlen as Hlen.
    destruct b; cbn [filter_kept mask_sizes map group_by_sizes] in Hm |- *.
    + destruct l1 as [ | y l1]; [ discriminate Hm | ].
      cbn [map] in Hm. injection Hm as Hy Hm.
      cbn [firstn skipn]. constructor.
      * cbn. rewrite Hy. reflexivity.
      * exact (IH l1 l Hlen Hm).
    + cbn [firstn skipn]. constructor; [ reflexivity | ].
      exact (IH l1 l Hlen Hm).
Qed.

Lemma sizes_grouped_decisions (gs : list (list param_decision)) :
  map (@length flambda_kind)
    (unarize_per_parameter (arity_of_grouped_decisions gs))
  = map (fun ds => length (kept_kinds ds)) gs.
Proof.
  unfold unarize_per_parameter, arity_of_grouped_decisions.
  rewrite !map_map. apply map_ext. intros ds. cbn [unarize_component].
  rewrite unarize_singletons. reflexivity.
Qed.

Lemma kept_sizes (pd : list param_decision) :
  map (fun ds => length (kept_kinds ds)) (map (fun d => [d]) pd)
  = mask_sizes (map is_kept pd).
Proof.
  unfold mask_sizes. rewrite !map_map. apply map_ext.
  intros [k | ]; reflexivity.
Qed.

Lemma length_unarize (ar : arity) :
  length (unarize ar)
  = list_sum (map (@length flambda_kind) (unarize_per_parameter ar)).
Proof.
  unfold unarize. rewrite length_flat_map_sum.
  unfold unarize_per_parameter. rewrite map_map. reflexivity.
Qed.

Lemma list_sum_ones (n : nat) : list_sum (repeat 1%nat n) = n.
Proof.
  induction n as [ | n IH]; [ reflexivity | ].
  change (list_sum (repeat 1%nat (S n)))
    with (1 + list_sum (repeat 1%nat n))%nat.
  rewrite IH. reflexivity.
Qed.

Lemma kept_count_sizes (mask : list bool) :
  kept_count mask = list_sum (mask_sizes mask).
Proof.
  unfold kept_count, mask_sizes.
  induction mask as [ | b mask IH]; [ reflexivity | ].
  destruct b; cbn [filter length map];
    change (list_sum (?x :: ?l)) with (x + list_sum l)%nat; rewrite IH;
    reflexivity.
Qed.

Section KeptRebuilt.

Variable sol0 : solution.
Variable AP : node -> Prop.
Variables X1 X : finite_map code_dep.

(* The code that the first rebuild gives code whose parameters each have
   one component, whose decisions keep the results: the preparation of
   both is a step, by [step_prepare_code_mask] with the mask of the
   decisions of the parameters. *)
Lemma step_prepare_code_mask_rebuilt (pm : position_map) (w0 : node)
    (r : list (node * node)) (a1 a : acc) (F : facts) (sol : solution)
    (cc : node -> bool) (cds : finite_map code_dep) (pdc : bool)
    (ucids : list code_id) (codes : finite_map code_metadata)
    (ff : positive) (id : code_id) (params : list variable) (mc : variable)
    (rk ek : continuation) (md : code_metadata) (body : expr)
    (pd rd : list param_decision) :
  sim sol0 AP X1 X r (facts_moved pm a1) a ->
  code_calling_convention_change sol cc cds ucids id md
  = Changing_calling_convention pd rd ->
  cm_is_tupled md = false ->
  map (@length flambda_kind) (unarize_per_parameter (cm_params_arity md))
  = repeat 1%nat (length pd) ->
  length (kept_kinds rd) = length (unarize (cm_result_arity md)) ->
  let c1 :=
    rebuild_code_cc F sol cc cds pdc ucids codes ff None id
      (Code params mc rk ek md body)
  in
  find (fun q => node_eqb (fst q) (prep_known c1 a1)) pm
  = Some (w0, kept_positions (map is_kept pd)) ->
  (∀ (k : positive) (i : nat),
     Node_made k <> prep_known c1 a1 -> (acc_next a1 <= k)%positive ->
     (k < acc_next (prepare_code id c1 a1))%positive ->
     moved pm (Node_made k) i = i) ->
  ∃ r' b1 b cd1 cd,
    prepare_code id c1 a1 = add_code_dep id cd1 b1
    ∧ prepare_code id (Code params mc rk ek md body) a = add_code_dep id cd b
    ∧ stepped sol0 AP X1 X r (facts_moved pm a1) r' (facts_moved pm b1) b
    ∧ all_below (acc_next b1) (cd_nodes cd1)
    ∧ cd_mask r' (map is_kept pd) cd1 cd.
Proof.
  intros Hs Hch Ht Hsingle Hres c1 Hpm Hoth.
  assert (Ec1 : ∃ body1,
             c1 = Code (filter_kept (map is_kept pd) params) mc rk ek
                    (changed_code_metadata md pd rd) body1).
  { unfold c1. cbn [rebuild_code_cc]. rewrite Hch. cbn beta iota zeta.
    eexists. reflexivity. }
  destruct Ec1 as (body1 & Ec1). rewrite Ec1 in Hpm, Hoth |- *.
  assert (Hlp : length (unarize (cm_params_arity md)) = length pd).
  { rewrite length_unarize, Hsingle. apply list_sum_ones. }
  assert (Hgc : group_by_parameter (cm_params_arity md) pd
                = map (fun d => [d]) pd).
  { unfold group_by_parameter. rewrite Hsingle. apply group_by_sizes_ones. }
  assert (Hsz1 : map (@length flambda_kind)
                   (unarize_per_parameter
                      (cm_params_arity (changed_code_metadata md pd rd)))
                 = mask_sizes (map is_kept pd)).
  { cbn [changed_code_metadata cm_params_arity].
    rewrite sizes_grouped_decisions, Hgc. apply kept_sizes. }
  refine (step_prepare_code_mask sol0 AP X1 X pm (map is_kept pd) w0 r a1 a
            id
            (Code (filter_kept (map is_kept pd) params) mc rk ek
               (changed_code_metadata md pd rd) body1)
            (Code params mc rk ek md body) Hs eq_refl Ht _ _ _ _ Hpm Hoth).
  - unfold code_result_kinds, code_result_arity, unarize.
    cbn [changed_code_metadata cm_result_arity arity_of_decisions flat_map
         unarize_component].
    rewrite unarize_singletons, app_nil_r. exact Hres.
  - rewrite length_map. exact (eq_sym Hlp).
  - unfold code_params_kinds, code_params_arity.
    rewrite length_unarize, Hsz1. apply kept_count_sizes.
  - intros f l1 l _ Hl Hm. apply groups_prefix_at_least_one.
    unfold group_by_parameter. cbn [code_params_arity].
    rewrite Hsz1, Hsingle.
    unfold code_params_kinds, code_params_arity in Hl. rewrite Hlp in Hl.
    rewrite <- Hl, group_by_sizes_ones.
    apply groups_prefix_mask; [ rewrite length_map; exact Hl | exact Hm ].
Qed.

End KeptRebuilt.

(* ======================================================================== *)
(* The parameters of the body of masked code                                *)
(* ======================================================================== *)

Lemma combine_filter_kept {A B : Type} (mask : list bool) :
  ∀ (l : list A) (l' : list B),
    length l = length l' ->
    combine (filter_kept mask l) (filter_kept mask l')
    = filter_kept mask (combine l l').
Proof.
  induction mask as [ | b mask IH]; intros l l' Hl.
  - revert l' Hl. induction l as [ | x l IHl]; intros l' Hl;
      destruct l' as [ | y l']; try discriminate Hl; [ reflexivity | ].
    cbn [filter_kept combine]. f_equal. apply IHl.
    cbn in Hl. injection Hl as Hl. exact Hl.
  - destruct l as [ | x l], l' as [ | y l']; try discriminate Hl;
      [ reflexivity | ].
    cbn in Hl. injection Hl as Hl.
    destruct b; cbn [filter_kept combine]; [ f_equal | ]; apply IH; exact Hl.
Qed.

Lemma facts_moved_add_unmoved (pm : position_map) (L : list fact) (a : acc) :
  (∀ g, g ∈ L -> unmoved g) ->
  facts_moved pm (add_facts L a) = add_facts L (facts_moved pm a).
Proof.
  intros H. rewrite facts_moved_add. f_equal.
  rewrite <- (map_id L) at 2. apply map_ext_in. intros g Hg. exact (H g Hg pm).
Qed.

Section KeptParams.

Variable sol : solution.
Variable AP : node -> Prop.
Variables X1 X : finite_map code_dep.

(* The aliases of the parameters of the body of code: those of the first
   rebuilt unit, of the parameters that [mask] keeps, renamed, are those
   of the unit; no map moves an alias. *)
Lemma step_code_params_mask (pm : position_map) (r : list (node * node))
    (a1 a : acc) (my_closure : variable) (params : list variable)
    (mask : list bool) (cd1 cd : code_dep) :
  sim sol AP X1 X r (facts_moved pm a1) a -> cd_mask r mask cd1 cd ->
  length params = length (cd_params cd) ->
  all_below (acc_next a1) (cd_nodes cd1) ->
  sim sol AP X1 X r
    (facts_moved pm
       (add_facts
          (Fact_alias (Node_variable my_closure) (cd_my_closure cd1)
           :: map (fun '(p, arg) => Fact_alias (Node_variable p) arg)
                (combine (filter_kept mask params) (cd_params cd1)))
          a1))
    (add_facts
       (Fact_alias (Node_variable my_closure) (cd_my_closure cd)
        :: map (fun '(p, arg) => Fact_alias (Node_variable p) arg)
             (combine params (cd_params cd)))
       a).
Proof.
  intros Hs (Hp & Hm & _) Hlen Hb.
  rewrite facts_moved_add_unmoved.
  2: { intros g [<- | Hg]; [ intros pm'; reflexivity | ].
       apply in_map_iff in Hg as ([p arg] & <- & _). intros pm'.
       reflexivity. }
  pose proof (sim_keys _ _ _ _ _ _ _ Hs) as Hk.
  apply (sim_add_in sol AP X1 X); [ exact Hs | ]. intros g [<- | Hg].
  - split.
    + left. cbn [rename_fact map_fact].
      rewrite renamed_variable' by exact Hk. rewrite Hm. reflexivity.
    + intros x Hx. cbn in Hx. destruct Hx as [<- | [<- | []]];
        [ exact I | ].
      apply Hb. unfold cd_nodes. apply in_or_app. right. left. reflexivity.
  - apply in_map_iff in Hg as ([p arg1] & <- & Hin). split.
    + right. apply in_map_iff. exists (p, renamed r arg1).
      cbn [rename_fact map_fact]. rewrite renamed_variable' by exact Hk.
      split; [ reflexivity | ].
      apply (filter_kept_in mask).
      rewrite <- (combine_filter_kept mask params (cd_params cd) Hlen), <- Hp.
      exact (in_combine_map (renamed r) _ _ _ _ Hin).
    + intros x Hx. cbn in Hx. destruct Hx as [<- | [<- | []]];
        [ exact I | ].
      apply Hb. unfold cd_nodes. apply in_or_app. left.
      exact (in_combine_r _ _ _ _ Hin).
Qed.

End KeptParams.

(* ======================================================================== *)
(* A call of masked code, with its continuations                            *)
(* ======================================================================== *)

Lemma facts_moved_find_cont (pm : position_map) (env : traverse_env)
    (k : continuation) (n : nat) (a : acc) :
  find_cont env k n (facts_moved pm a)
  = (fst (find_cont env k n a), facts_moved pm (snd (find_cont env k n a))).
Proof.
  unfold find_cont.
  destruct (lookup k (FlambdaReaperTraversal.env_conts env));
    [ reflexivity | ].
  rewrite facts_moved_fresh_list. destruct (fresh_list n a) as [ps b].
  cbn [fst snd]. rewrite facts_moved_add_unmoved; [ reflexivity | ].
  intros g Hg. apply in_map_iff in Hg as (p & <- & _). intros pm'.
  reflexivity.
Qed.

(* The node of the witness of the call [ap] that [traverse_apply] makes
   from [a]. *)
Definition apply_witness_node (env : traverse_env) (ap : apply_expr)
    (a : acc) : node :=
  let '(_, a) :=
    find_cont env (ap_continuation ap) (length (unarize (ap_return_arity ap)))
      a
  in
  let '(exn_params, a) :=
    find_cont env (ap_exn_continuation ap)
      (S (length (ap_exn_extra_args ap))) a
  in
  match exn_params with
  | [] => Node_made (acc_next (snd (fresh a)))
  | _ :: _ => Node_made (acc_next a)
  end.

Section KeptApply.

Variable sol : solution.
Variable AP : node -> Prop.
Variables cds1 cds : finite_map code_dep.

Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

(* [step_apply_le] for a call of code whose parameters [mask] keeps: the
   continuations and the exception argument as there, no map moving the
   facts they add, then [step_call_kind_mask]. *)
Lemma step_apply_mask (pm : position_map) (mask : list bool) (w0 : node)
    (K : list continuation) (masks : finite_map (list bool))
    (en : rebuild_env) (r : list (node * node)) (a1 a : acc)
    (env1 env : traverse_env) (ap ap1 : apply_expr) :
  sim r (facts_moved pm a1) a -> env_rel K masks r (acc_next a1) env1 env ->
  rconts en = masks ->
  ap_continuation ap ∈ K -> ap_exn_continuation ap ∈ K ->
  call_conts_kept masks ap = true ->
  ap_callee ap1 = ap_callee ap ->
  ap_call_kind ap1 <> Indirect_unknown_arity ->
  ap_continuation ap1 = ap_continuation ap ->
  ap_exn_continuation ap1 = ap_exn_continuation ap ->
  ap_return_arity ap1 = ap_return_arity ap ->
  ap_exn_extra_args ap1 = rebuild_exn_extra_args sol en ap ->
  length mask = length (ap_args ap) ->
  Forall2 (arg_le AP) (ap_args ap1) (filter_kept mask (ap_args ap)) ->
  ck_rel cds1 cds (env_should_preserve_direct_calls env)
    (env_unit_code_ids env)
    (ap_call_kind ap1) (ap_call_kind ap) ->
  find (fun q => node_eqb (fst q) (apply_witness_node env1 ap1 a1)) pm
  = Some (w0, kept_positions mask) ->
  ∃ r', stepped r (facts_moved pm a1) r'
          (facts_moved pm (traverse_apply env1 ap1 a1))
          (traverse_apply env ap a).
Proof.
  intros Hs Henv Hen HkK HekK Hkept Hcal Hnu Hk Hek Hra Hex Hlen Hargs Hck
    Hpm.
  unfold call_conts_kept in Hkept. apply andb_true_iff in Hkept as [Hkr Hke].
  pose proof (exn_extra_simples_rebuilt sol en ap ap1 Hex) as Hxs.
  rewrite Hen in Hxs.
  unfold apply_witness_node in Hpm.
  unfold traverse_apply. rewrite Hk, Hek, Hra in Hpm |- *.
  set (k := ap_continuation ap) in *.
  set (ek := ap_exn_continuation ap) in *.
  set (n := length (unarize (ap_return_arity ap))) in *.
  destruct (find_cont env1 k n a1) as [rs1 b1] eqn:K1.
  destruct (find_cont env k n a) as [rs b] eqn:K0.
  assert (K1' : find_cont env1 k n (facts_moved pm a1)
                = (rs1, facts_moved pm b1))
    by (rewrite facts_moved_find_cont, K1; reflexivity).
  destruct (step_find_cont sol AP cds1 cds r (facts_moved pm a1) a
              (facts_moved pm b1) b env1 env k (lookup k masks) n n rs1 rs
              Hs (er_conts _ _ _ _ _ _ Henv k HkK) (fun _ => eq_refl) K1' K0)
    as (r1 & (Hs1 & He1 & Hk1) & Hps1).
  cbn [acc_next facts_moved] in He1, Hk1, Hps1.
  pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hkeys1.
  assert (Hrs : map (renamed r1) rs1 = rs ∧ all_below (acc_next b1) rs1).
  { destruct (lookup k masks) as [mask' | ] eqn:Lm; [ | exact Hps1 ].
    destruct Hps1 as (params & -> & ->). rewrite filter_kept_true by exact Hkr.
    split; [ apply map_renamed_variables; exact Hkeys1
           | apply all_below_variables ]. }
  destruct Hrs as [Hrs Hbrs].
  assert (Hcount : lookup ek masks = None ->
                   S (length (ap_exn_extra_args ap1))
                   = S (length (ap_exn_extra_args ap))).
  { intros Hn. rewrite Hex. unfold rebuild_exn_extra_args. rewrite Hen.
    unfold ek in Hn. rewrite Hn.
    rewrite length_map. reflexivity. }
  destruct (find_cont env1 ek (S (length (ap_exn_extra_args ap1))) b1)
    as [eps1 c1] eqn:X1'.
  destruct (find_cont env ek (S (length (ap_exn_extra_args ap))) b)
    as [eps c] eqn:X0.
  assert (X1m : find_cont env1 ek (S (length (ap_exn_extra_args ap1)))
                  (facts_moved pm b1)
                = (eps1, facts_moved pm c1))
    by (rewrite facts_moved_find_cont, X1'; reflexivity).
  destruct (step_find_cont sol AP cds1 cds r1 (facts_moved pm b1) b
              (facts_moved pm c1) c env1 env ek (lookup ek masks) _ _
              eps1 eps Hs1
              (er_conts _ _ _ _ _ _ (env_rel_ext _ _ _ _ _ _ _ _ He1 Hk1 Henv)
                 ek HekK)
              Hcount X1m X0)
    as (r2 & (Hs2 & He2 & Hk2) & Hps2).
  cbn [acc_next facts_moved] in He2, Hk2, Hps2.
  pose proof (sim_keys _ _ _ _ _ _ _ Hs2) as Hkeys2.
  cbv beta iota zeta in Hpm.
  set (xs := exn_extra_simples ap) in *.
  (* The exception argument. *)
  assert (Exn : ∃ r3 e1 d1 e d,
    match eps1 with
    | [] => fresh c1
    | exn_param :: extra_params =>
      (exn_param,
       add_facts
         (map (fun '(p, s) => Fact_alias p (node_of_simple s))
            (combine extra_params (exn_extra_simples ap1)))
         (note_simples (exn_extra_simples ap1) c1))
    end = (e1, d1)
    ∧ match eps with
      | [] => fresh c
      | exn_param :: extra_params =>
        (exn_param,
         add_facts
           (map (fun '(p, s) => Fact_alias p (node_of_simple s))
              (combine extra_params xs))
           (note_simples xs c))
      end = (e, d)
    ∧ stepped r2 (facts_moved pm c1) r3 (facts_moved pm d1) d
    ∧ renamed r3 e1 = e ∧ below (acc_next d1) e1
    ∧ match eps1 with
      | [] => Node_made (acc_next (snd (fresh c1)))
      | _ :: _ => Node_made (acc_next c1)
      end = Node_made (acc_next d1)).
  { assert (Alias : ∀ (rest : list node) (p : node),
              facts_moved pm
                (add_facts
                   (map (fun '(p, s) => Fact_alias p (node_of_simple s))
                      (combine rest (exn_extra_simples ap1)))
                   (note_simples (exn_extra_simples ap1) c1))
              = add_facts
                  (map (fun '(p, s) => Fact_alias p (node_of_simple s))
                     (combine rest (exn_extra_simples ap1)))
                  (note_simples (exn_extra_simples ap1)
                     (facts_moved pm c1))).
    { intros rest p. rewrite facts_moved_add_unmoved,
        facts_moved_note_simples; [ reflexivity | ].
      intros g Hg. apply in_map_iff in Hg as ([q s'] & <- & _).
      intros pm'. reflexivity. }
    destruct (lookup ek masks) as [mask' | ] eqn:Lm.
    - destruct Hps2 as (params & -> & ->).
      destruct params as [ | p rest].
      + cbn [map filter_kept]. replace (filter_kept mask' (@nil variable))
          with (@nil variable) by (destruct mask'; reflexivity).
        cbn [map]. destruct (fresh c1) as [e1 d1] eqn:F1,
          (fresh c) as [e d] eqn:F0.
        assert (F1' : fresh (facts_moved pm c1) = (e1, facts_moved pm d1))
          by (rewrite facts_moved_fresh, F1; reflexivity).
        destruct (step_fresh sol AP cds1 cds r2 _ c _ d e1 e Hs2 F1' F0)
          as (r3 & S3 & He & Hbe).
        cbn [acc_next facts_moved] in Hbe.
        exists r3, e1, d1, e, d. cbn [snd]. auto 8.
      + rewrite (filter_kept_head mask' p rest Hke). cbn [map].
        eexists r2, (Node_variable p), _, (Node_variable p), _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ apply renamed_variable'; exact Hkeys2
                          | split; [ rewrite acc_next_add_facts,
                                       acc_next_note_simples; cbn; exact I
                                   | rewrite acc_next_add_facts,
                                       acc_next_note_simples;
                                     reflexivity ] ] ].
        rewrite Alias by exact (Node_variable p).
        apply stepped_same; [ | cbn [acc_next facts_moved];
                                rewrite acc_next_add_facts,
                                  acc_next_note_simples;
                                cbn [acc_next facts_moved]; lia ].
        rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
        * apply pairs_filter_kept; [ exact Hkeys2 | ].
          intros s. apply rewrite_simple_le.
        * apply all_below_variables.
        * eapply incl_tran; [ apply symbols_sublist, filter_kept_incl | ].
          apply symbols_map_rewrite.
    - destruct Hps2 as [Hm Hb2].
      destruct eps1 as [ | p1 rest1]; subst eps; cbn [map].
      + destruct (fresh c1) as [e1 d1] eqn:F1, (fresh c) as [e d] eqn:F0.
        assert (F1' : fresh (facts_moved pm c1) = (e1, facts_moved pm d1))
          by (rewrite facts_moved_fresh, F1; reflexivity).
        destruct (step_fresh sol AP cds1 cds r2 _ c _ d e1 e Hs2 F1' F0)
          as (r3 & S3 & He & Hbe).
        cbn [acc_next facts_moved] in Hbe.
        exists r3, e1, d1, e, d. cbn [snd]. auto 8.
      + eexists r2, p1, _, (renamed r2 p1), _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ reflexivity | split ] ].
        * rewrite Alias by exact p1.
          apply stepped_same; [ | cbn [acc_next facts_moved];
                                  rewrite acc_next_add_facts,
                                    acc_next_note_simples;
                                  cbn [acc_next facts_moved]; lia ].
          rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
          -- apply pairs_renamed. intros s. apply rewrite_simple_le.
          -- intros q Hq. apply Hb2. right. exact Hq.
          -- apply symbols_map_rewrite.
        * rewrite acc_next_add_facts, acc_next_note_simples.
          apply Hb2. left. reflexivity.
        * rewrite acc_next_add_facts, acc_next_note_simples. reflexivity. }
  destruct Exn as (r3 & e1 & d1 & e & d & -> & -> & (Hs3 & He3 & Hk3) & Hre
                   & Hbe & Hnode).
  rewrite Hnode in Hpm.
  cbn [acc_next facts_moved] in He3, Hk3.
  destruct (step_call_kind_mask sol AP cds1 cds pm mask w0 r3 d1 d env1 env
              ap1 ap rs1 rs e1 e Hs3
              (er_code _ _ _ _ _ _ Henv) (er_pres _ _ _ _ _ _ Henv)
              (er_ucids _ _ _ _ _ _ Henv) Hcal Hnu Hlen Hargs)
    as (r4 & S4).
  - rewrite (map_renamed_ext r1 r3 (acc_next b1) rs1); [ exact Hrs | | ].
    + exact (ext_trans r1 r2 r3 _ _ Hk2 He2 He3).
    + exact Hbrs.
  - exact (all_below_mono _ _ _ (Pos.le_trans _ _ _ Hk2 Hk3) Hbrs).
  - exact Hre.
  - exact Hbe.
  - exact Hck.
  - exact Hpm.
  - exists r4. eapply stepped_trans; [ | exact S4 ].
    split; [ exact Hs3 | split; [ | cbn [acc_next facts_moved]; lia ] ].
    cbn [acc_next facts_moved].
    apply (ext_trans r r1 r3 _ (acc_next b1) Hk1 He1).
    exact (ext_trans r1 r2 r3 _ _ Hk2 He2 He3).
Qed.

End KeptApply.
